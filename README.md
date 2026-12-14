# 九路围棋 AI

一个用 Python 和 PyTorch 实现的九路围棋实验项目。它通过自我对弈生成数据，用策略与价值网络引导蒙特卡洛树搜索（MCTS），并用搜索和终局的结果更新网络。Pygame 界面支持人机对弈、SGF 复盘和摆棋练习。

本仓库提供从零开始训练所需的源码。训练过程会在本地生成模型权重、经验池、棋谱和日志，这些运行产物已加入 `.gitignore`。

## 安装与运行

在项目目录打开 PowerShell，使用已经安装的 Python 创建虚拟环境并安装依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 人机对弈

```powershell
.\.venv\Scripts\python.exe Go_play.py --workers 4
```

程序从项目目录读取 `go_model.pt`。首次运行时若没有权重，AI 会使用随机初始化的网络进行搜索。训练完成后重新打开界面即可加载已保存的模型。

对弈时可以选边、查看或保存棋谱，也可以从实战中的某一手继续练习。打开棋谱和输入跳转手数的对话框需要 Python 自带的 Tk 支持。

### 自我对弈训练

先用较小的轮次试跑。下面的命令用 CPU 下两局自弈并训练一轮，仍须等每局下完才会收到样本。

```powershell
.\Train.cmd --iterations 1 --games 2 --self-play-workers 1 --search-device cpu --training-device cpu
```

持续训练可以直接运行以下命令，或在 Windows 上双击 `Train.cmd`。在训练终端按 Ctrl+C 保存并停止，之后再次启动会尝试从存档续训。

```powershell
.\Train.cmd
```

默认由 CPU 执行搜索，网络训练自动选择可用的 CUDA、Intel XPU 或 CPU。已安装相应加速版 PyTorch 时，可用 `--search-device cuda` 或 `--search-device xpu` 将网络推理交给加速设备。多进程对弈时，相同模型的推理请求可以合批，棋盘规则和树搜索仍在 CPU 上运行。运行 `.\.venv\Scripts\python.exe Go_training.py --help` 可查看参数列表。

## 源码结构

| 文件 | 作用 |
| --- | --- |
| [Go_board.py](Go_board.py) | 棋盘、气与提子、合法落子、全同禁着、双停终局和面积计分 |
| [Go_tactics.py](Go_tactics.py) | 局部战术读取，包括征子、提子应手和角部战斗 |
| [Go_search.py](Go_search.py) | PUCT 树搜索、叶节点评估、回传、复用子树和并行选着 |
| [Go_training.py](Go_training.py) | 局面编码、神经网络、自弈、经验池、参数更新与模型晋级 |
| [Go_inference.py](Go_inference.py) | 训练和评估时的多进程推理通信及批处理 |
| [Go_play.py](Go_play.py) | Pygame 人机界面、争议续弈、复盘与摆棋 |
| [Go_sgf.py](Go_sgf.py) | 读取和保存 SGF，并重建棋谱历史和练习起始局面 |
| [match_test.py](match_test.py) | 让两个已有模型在相同开局下交换黑白进行评估 |
| [Train.cmd](Train.cmd) | Windows 训练入口，调用项目虚拟环境中的 Python |

## 网络如何引导搜索

网络读取 $16\times9\times9$ 的特征张量，其中包含棋子、合法点、气、落子后剩余气、提子、自打吃和征子等信息。主干宽度为 48 通道，共九层卷积。四个输出分别预测 82 个动作的策略分数（81 个棋盘点及 PASS）、当前方价值、当前方目差及 81 个点的归属。

1. **选择。** 策略头的分数经合法着法掩码和 softmax 得到先验 $P(s,a)$。基本选择分数使用下面的公式。$Q(s,a)$ 是当前方视角的动作价值，$M(s,a)$ 是对应的目差估计，$N(s)$ 是父节点访问数，$N(s,a)$ 是动作访问数。未访问的动作以父节点估计减 $0.15$ 作为初始价值。启用战术搜索时，根节点还可以使用局部读取结果。

   $$
   Q(s,a)+0.10\tanh\!\left(\frac{M(s,a)}{10}\right)
   +c_{\mathrm{puct}}P(s,a)\frac{\sqrt{\max(1,N(s))}}{1+N(s,a)}
   $$

2. **评估与回传。** 新叶节点用网络预测胜负价值和目差，已终局的叶节点用规则计算。回传每跨过一手就切换执棋方，价值和目差因此取反。一次搜索重复此过程并累积根节点的访问次数。
3. **落子与训练标签。** 自弈开局按搜索后的分布保留探索，之后优先选择访问次数最高的着法。策略目标 $\pi(a\mid s)$ 来自正常搜索访次的归一化，即 $N(s,a)/\sum_b N(s,b)$。训练后的网络为下一轮搜索提供新的先验和叶节点评估。

## 训练与晋级

每轮用当前模型自弈，终局后给保留的局面加上胜负 $z$、目差 $d$ 和逐点归属 $\mathbf{o}$。深搜局面通常也用于训练策略头，抽中的浅搜局面用于学习胜负、目差和归属。经验池装满后按入池顺序淘汰最旧样本，训练时对棋盘做旋转、镜像增强。

损失由策略交叉熵、价值均方误差、目差均方误差、逐点归属二元交叉熵和 L2 正则组成。默认权重如下，模型用 Adam 更新。

$$
L=L_{\mathrm{policy}}
  +\mathrm{MSE}(\hat v,z)
  +0.001\,\mathrm{MSE}(\hat d,d)
  +\mathrm{BCEWithLogits}(\hat{\mathbf{o}},\mathbf{o})
  +10^{-5}\lVert\theta\rVert_2^2
$$

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `--games` | 200 | 每轮自弈局数 |
| `--deep-simulations` | 400 | 深搜回合的模拟次数 |
| `--shallow-simulations` | 80 | 浅搜回合的模拟次数 |
| `--deep-probability` | 0.25 | 每手选择深搜的概率 |
| `--shallow-sample-probability` | 0.50 | 浅搜局面入池的抽样概率 |
| `--max-moves` | 130 | 自弈与晋级对局的手数上限，未正常终局的截断局不产生标签 |
| `--buffer-size` | 1,000,000 | 经验池容量 |
| `--batch-size` | 256 | 每次更新的批量大小 |
| `--gate-games` | 0 | 晋级赛局数，默认直接采用每轮更新后的候选模型 |

经验池为空时，前两局用深搜 160 次、浅搜 64 次的预热预算。需要在训练中评估晋级时，可以加 `--gate-games 26`。候选模型与旧冠军在同一开局交换黑白，共执黑 13 局、执白 13 局，两种颜色均至少赢 7 局且全部正常终局才会晋级。晋级对局的有效样本可用于后续轮次训练。

### 对比已有模型

在项目目录放好两个已生成的模型。下面用 50 对开局对比 `go_model.pt` 与 `baseline.pt`，每对交换黑白，共 100 局，每手 800 次模拟，使用 4 个 CPU 工作者。

```powershell
.\.venv\Scripts\python.exe match_test.py . go_model.pt baseline.pt 800 50 4 match-results.json
```

`A_rate` 是第一个模型的获胜局数除以计划总局数。可同时查看 `completed` 和分色胜场，判断有多少对局实际正常完成。

## 围棋规则与计分

使用固定的九路面积计分配置。白贴 6.5，禁止自杀和局面全同，双方连续 PASS 后结算。搜索时前 50 手若有普通合法着法则限制 PASS，争议续弈可按清算规则继续。

终局先用 Benson 方法确定无条件活棋及安全区域，再从计分副本移除整块处于对方已证明安全区域内的棋子。按四连通空域判断归属，面积为保留棋子数与归属空点数之和，白方再加贴目。复杂死活可以在界面选择争议续弈，通过实际落子解决。训练标签与界面计分共用规则模块。

## 本地运行产物

| 文件或目录 | 作用 |
| --- | --- |
| `go_model.pt` | 当前发布的模型，供人机对弈加载 |
| `Go_old_best_model.pt` | 最近一次更换冠军前的模型权重 |
| `go_training_state.pt` | 续训存档，包含候选、冠军、Adam 状态、经验池和进度 |
| `go_training_state.progress.log` | 逐局样本数、累计样本数和每轮晋级结果 |
| `go_training_state.history/` | 各轮配置、运行状态、模型、棋谱和 `evaluation.json` |
| `human_games/` 与 `practice_positions/` | 人机棋谱及可重复使用的练习局面 |

## 参考资料

- [KataGo 规则说明](https://lightvector.github.io/KataGo/rules.html)
- [Minigo 围棋规则实现](https://github.com/tensorflow/minigo/blob/master/go.py)
- [SGF FF[4] 属性说明](https://www.red-bean.com/sgf/properties.html)
