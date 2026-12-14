"""用同一设备为多个围棋搜索进程批量评估局面。"""
import copy
import threading
from functools import partial
from queue import Empty
from time import monotonic

import torch


@torch.inference_mode()
def network_outputs(network, device, states):
    logits, value, score, _ = network(states.to(device))
    return torch.cat((logits, value[:, None], score[:, None]), dim=1).cpu()


class InferenceClient:
    def __init__(self, slot, requests, reply, cancel, failed):
        self.slot, self.requests, self.reply = slot, requests, reply
        self.cancel, self.failed = cancel, failed

    def for_model(self, model):
        return partial(self.predict, model)

    def predict(self, model, states):
        shape = tuple(states.shape)
        self.requests.put((self.slot, model, shape, states.numpy().tobytes()))
        while not self.cancel.is_set() and not self.failed.is_set():
            if self.reply.poll(0.05):
                values = torch.frombuffer(bytearray(self.reply.recv_bytes()), dtype=torch.float32)
                return values.reshape(shape[0], -1)
        raise RuntimeError('批量推理已取消或服务异常退出')


class InferenceClients:
    def __init__(self, context, workers, cancel):
        self.requests = context.Queue()
        self.cancel, self.failed = cancel, context.Event()
        self.next_slot = context.Value('i', 0)
        pairs = [context.Pipe(duplex=False) for _ in range(workers)]
        self.replies, self.senders = zip(*pairs)

    def claim(self):
        self.requests.cancel_join_thread()
        with self.next_slot.get_lock():
            slot = self.next_slot.value
            self.next_slot.value += 1
        return InferenceClient(slot, self.requests, self.replies[slot], self.cancel, self.failed)


class BatchedInference:
    def __init__(self, networks, device, context, workers, cancel, *, batch_size, wait_ms):
        self.networks = tuple(copy.deepcopy(network).eval() for network in networks)
        self.device = device
        self.clients = InferenceClients(context, workers, cancel)
        self.batch_size, self.wait_seconds = batch_size, wait_ms / 1000
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._serve, name='go-batched-inference')

    def __enter__(self):
        self.thread.start()
        try:
            self.ready.wait()
            if self.error is not None:
                raise RuntimeError(f'{self.device} 批量推理初始化失败') from self.error
            return self
        except BaseException:
            self._close()
            raise

    def __exit__(self, exc_type, exc, traceback):
        self._close()
        if self.error is not None and not isinstance(exc, KeyboardInterrupt):
            raise RuntimeError(f'{self.device} 批量推理失败：{self.error}') from self.error

    def _close(self):
        self.stop.set()
        self.thread.join()
        self.clients.requests.close()
        for pipe in (*self.clients.replies, *self.clients.senders):
            pipe.close()

    def _serve(self):
        try:
            for network in self.networks:
                network.to(self.device)
            self.ready.set()
            while not self.stop.is_set() and not self.clients.cancel.is_set():
                try:
                    first = self.clients.requests.get(timeout=0.05)
                except Empty:
                    continue
                pending = [first]
                count = first[2][0]
                deadline = monotonic() + self.wait_seconds
                while count < self.batch_size:
                    try:
                        request = self.clients.requests.get(timeout=max(0, deadline - monotonic()))
                    except Empty:
                        break
                    pending.append(request)
                    count += request[2][0]
                self._evaluate(pending)
        except Exception as error:
            self.error = error
            self.clients.failed.set()
        finally:
            self.ready.set()

    def _evaluate(self, requests):
        by_model = {}
        for slot, model, shape, data in requests:
            states = torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(shape)
            by_model.setdefault(model, []).append((slot, states))
        for model, group in by_model.items():
            inputs = torch.cat([states for _, states in group])
            chunks = [network_outputs(self.networks[model], self.device, batch)
                      for batch in inputs.split(self.batch_size)]
            outputs = torch.cat(chunks)
            for (slot, _), reply in zip(group, outputs.split([len(states) for _, states in group])):
                self.clients.senders[slot].send_bytes(reply.numpy().tobytes())
