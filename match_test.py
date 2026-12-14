r"""两个模型对弈测强弱（用项目自己的晋级赛代码 _play_gate_pair：同一随机开局交换黑白各下一盘）。

用法（在项目目录里）：
    .venv\Scripts\python.exe match_test.py . 新模型.pt 老模型.pt 800 50 12 结果.json
参数依次是：项目目录、模型A、模型B、每手模拟次数、开局对数（盘数=2倍）、进程数、结果文件。
输出里 A_rate 是 A 的胜率；100 盘时胜率标准误约 ±5%。
"""
import sys, json, time, multiprocessing as mp
src, pa, pb, sims, pairs, workers, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
sys.path.insert(0, src)
from types import SimpleNamespace
_E = None
def init(pa, pb):
    global _E
    import torch; torch.set_num_threads(1)
    import Go_training as T
    nets = []
    for p in (pa, pb):
        n = T.new_network(); T.load_model_weights(n, torch.load(p, map_location='cpu', weights_only=True)); nets.append(n)
    _E = tuple(T.Evaluator(n, 'cpu') for n in nets)
def run(seed):
    import Go_training as T
    args = SimpleNamespace(gate_simulations=sims, max_moves=130, round_dir=None)
    r = T._play_gate_pair(_E, args, seed, seed)
    return r.wins, r.completed, r.black_wins
if __name__ == '__main__':
    t = time.time()
    with mp.get_context('spawn').Pool(workers, initializer=init, initargs=(pa, pb)) as pool:
        res = pool.map(run, [1000 + i for i in range(pairs)], chunksize=1)
    wins = sum(r[0] for r in res); done = sum(r[1] for r in res); bw = sum(r[2] for r in res)
    out_d = dict(A=pa, B=pb, sims=sims, games=2 * pairs, A_wins=wins, completed=done, A_wins_as_black=bw,
                 A_wins_as_white=wins - bw, A_rate=wins / (2 * pairs), minutes=round((time.time() - t) / 60, 1))
    print(out_d); json.dump(out_d, open(out, 'w'), indent=1)
