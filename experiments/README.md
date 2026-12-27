# 复现五子棋选项实验

脚本在本地对 4 个棋局各做 2 次前向计算。每局第二次把选项按 C、A、B 的顺序重新标成 A、B、C。比较两次的**落点**，可以检查同一棋局只改选项顺序时，首选是否保持不变。4 个案例适合演示，无法据此估计模型的总体棋力。

## 直接统计现有实验

在项目根目录运行 [compare.py](compare.py) 即可读取内置的 32 条记录。只用 Python 标准库，不需要安装依赖或加载模型。脚本仅读取 [samples.js](../samples.js) 中的 JSON 数组，不执行 JavaScript。

```sh
python experiments/compare.py
python experiments/compare.py --csv ../runs/summary.csv
python -m unittest discover -s experiments
```

| 条件 | 换序后改变首选 | 和原始条件相比改变首选 | 挡横线 J8 | 白棋成五 K7 | 堵斜线 H8 | 战术题总正确率 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 | 4/4 | — | 1/2 | 1/2 | 1/2 | 3/6 |
| 顺时针 90° | 2/4 | 5/8 | 0/2 | 0/2 | 0/2 | 0/6 |
| 左右镜像 | 3/4 | 4/8 | 0/2 | 1/2 | 1/2 | 2/6 |
| 屏蔽第 14 层第 3 个头 | 4/4 | 2/8 | 1/2 | 1/2 | 1/2 | 3/6 |

首选按三项权重的最大值确定，并列时取靠前的选项。脚本先核对棋谱和选项顺序，再将首选映射回原棋盘坐标。第一列统计每种条件下的 4 对换序，第二列固定题号和排列，和原始条件逐条比较。前三局各有一个直接获胜或必须防守的点，每局两种排序各计一次。第四局开局没有唯一答案，仅计入首选变化，不计入正确率。

也可对照自己用下文命令生成的文件。`--original` 可单独使用，其他条件可按需加入。`--rotated` 识别 90°、180° 或 270°，`--mirrored` 对应单独的左右镜像。请在同一模型和设置下每次只改变一个因素。文件中的模型类型和维度不足以唯一确定权重版本。

```sh
python experiments/compare.py --original ../runs/original.json --rotated ../runs/rotated.json --mirrored ../runs/mirrored.json --ablated ../runs/ablated.json --csv ../runs/details.csv
```

CSV 每个输入一行。`observed` 是当时棋盘上的首选，`mapped` 是原棋盘坐标。第四局的 `target` 和 `correct` 为空。`changed_by_reorder` 仅在每对的第二行记录。脚本拒绝覆盖已有 CSV。

## 环境与模型

在项目根目录运行以下命令。建议使用 Python 3.12 和单独的虚拟环境。依赖版本见 [requirements.txt](requirements.txt)。如需 GPU，请使用与设备匹配的 PyTorch 版本。

```sh
python -m pip install -r experiments/requirements.txt
python experiments/infer.py --help
```

实验脚本仅加载本地的 Hugging Face 格式目录和 safetensors 权重。默认读取已缓存的 [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) 固定版本。缓存中没有该版本时，可通过 `--embedding-model` 指定已有的本地模型目录。项目不附带权重，实验不会下载模型或执行仓库提供的自定义模型代码。

默认使用可用的 CUDA 设备，其他情况下使用 CPU。可通过 `--device cpu` 或 `--device cuda` 指定。计算使用 float32、显式注意力、评估模式和完整提示词，不使用聊天模板、采样或 KV 缓存。较大的模型可能需要更多内存。不同硬件和库版本可能导致浮点结果略有差异。

## 复现 QKV

在项目根目录运行以下命令。使用上文的固定模型和依赖，第一条命令需要一个未存放同名数据的目录。第二条命令只把数据打包到指定目录。省略 `--out` 会更新网站的 `qkv-data/`。

```sh
python experiments/qkv.py --output-dir runs/qkv
python experiments/pack_qkv.py runs/qkv --out runs/browser-qkv
node --test tests/qkv.test.cjs
```

[捕获脚本](qkv.py) 依照现有 32 条实验记录的提示词和干预条件重新推理，核对词元 ID、三个候选分数、每个位置的注意力和输出投影的输入。文件按原局、旋转、镜像、干预的顺序排列，每组 8 个文件。第 01 号文件对应第一局交换顺序后的输入。打包数据保存第 1、14、28 层的两个查询头与一组共享 K、V，具体编码见[本机接口](LIVE.md)。

[浏览器计算](../qkv-math.js)与模型使用相同的因果遮罩。对查询位置 $i$ 和读取位置 $j$，先计算 $s_{ij}=Q_i\cdot K_j/\sqrt{128}$。若 $j>i$，将该分数设为 $-\infty$。可见位置的权重和头输出为

$
w_{ij}=\frac{\exp(s_{ij}-m_i)}{\sum_{k=0}^i\exp(s_{ik}-m_i)},\qquad
O_i=\sum_{j=0}^i w_{ij} V_j,\qquad m_i=\max_{k\le i}s_{ik}.
$

减去行最大值能避免指数溢出，分子与分母同时缩放，权重保持不变。第 3、4 个查询头都使用第 2 组 K、V。Q 和 K 取归一化及旋转位置编码后的向量，V 取值投影输出。位置和维度从 0 开始，模型层与头从 1 开始。

在[关闭 L14 H3 的实验](https://haunted-pickle-orbit.github.io/GomokuLens/?view=3&head=3&layer=1#qkv)中，第 14 层的矩阵和色条展示干预前的值。程序在加权求和后、输出投影前才将 H3 的整个输出向量置零。与原局比较时，这一层的 Q、K、V 仍相同，第 28 层的向量已经改变。

[Node 测试](../tests/qkv.test.cjs)核验网站内置数据的 13,248 行注意力及部分 GPU 参考值。上面的测试命令读取仓库中的 `qkv-data/`，不会切换到 `runs/browser-qkv/`。普通的八条 JSON 导入文件只含汇总值。要查看新棋局的向量，可运行[本机实时服务](LIVE.md)。

### 比较两个头并遮掉一个词元

[打开固定示例](https://haunted-pickle-orbit.github.io/GomokuLens/?pair=1&qi=69&kj=0&dim=51&layer=1&omit=1#qkv)，选择第 14 层、查询位置 69、读取位置 0 和输出维度 51。各词元的贡献是该头的权重乘以对应的 V 分量。贡献按正负分别相加，两个小计再相加就是这个头在该维的输出。条形图按两头中的较大权重或较大贡献绝对值排序，也可以切回提示词顺序。

设选中位置的权重是 $w$，值分量为 $v$，原输出为 $o$。当 $w<1$ 时，把该位置的分数设为负无穷并重新归一化，相当于

$
o' = \frac{o-wv}{1-w}, \qquad o'-o=\frac{w(o-v)}{1-w}.
$

因此，即使 $wv>0$，只要 $v<o$，遮掉这一项仍会使加权平均值增大。示例里 $v$ 约为 0.52829，落在 H3 的 1.43800 和 H4 的 0.46911 之间。遮掉该项后，前者变为 1.53903，后者变为 0.43778。

[实现](../qkv-math.js)直接对剩余分数做稳定的 Softmax，避免在权重舍入成 1 时除以零。唯一可见位置禁止移除，未来位置原本就被遮罩。这个实验固定 Q、K、V，只重算所选查询行的两个头，不运行后续层。若同时打开 L14 H3 置零实验，这里展示的仍是送入输出投影之前、置零前的数值。

```sh
node --test tests/head-compare.test.cjs
```

## 注意力头输出干预

[进入实验](https://haunted-pickle-orbit.github.io/GomokuLens/sweep.html?p=2&swap=0&head=4&keep=60)。在第 14 层一次只缩放 H3 或 H4 中的一个头。该头完成注意力加权求和后，把所有词元的头输出乘以保留比例，再送入输出投影。提示词、模型权重和该层其他头的输入保持不变。每个采样点都会执行完整模型前向计算，后续各层可随干预发生变化。

[采集脚本](sweep.py)默认读取上文固定版本的本机缓存。需要复现时，在仓库根目录运行以下命令，指定一个尚不存在的输出文件。

```sh
python -B experiments/sweep.py --output runs/sweep-data.js
node --test tests/sweep.test.cjs
python -B -m unittest experiments.test_sweep
```

- 4 个原始棋局 × 2 种顺序 × 2 个注意力头 × 21 档比例，一共 336 次推理。保留比例从 0% 到 100%，间隔 5 个百分点。100% 对应未干预的模型，0% 对应将该头完全置零。
- [网页数据](../sweep-data.js)按原始组 8 条提示词的顺序排列。每个头保存缩放前末词的 128 维输出、逐档的三个分数和三选一概率。缩放前的向量可以通过原始 QKV 独立计算。重复生成的数据写入 `runs/`，上面的单测读取仓库中的内置数据。
- 本次 float32 采集的 H3 和 H4 100% 端点、H3 0% 端点均与已有对应样本的分数和概率一致。浏览器使用保存的实测点，连线只辅助阅读。首选不同的相邻点限定变化区间，不能凭此确定精确阈值。

| 固定条件 | 较高保留比例 | 较低保留比例 | 战术结果 |
|---|---|---|---|
| [第二局原顺序 H4](https://haunted-pickle-orbit.github.io/GomokuLens/sweep.html?p=2&swap=0&head=4&keep=60) | 65% 选 F8 | 60% 选 K7 | 白棋立即连五 |
| [第一局原顺序 H4](https://haunted-pickle-orbit.github.io/GomokuLens/sweep.html?p=1&swap=0&head=4&keep=65) | 70% 选 J8 | 65% 选 I7 | 黑棋可在 J8 连五 |

在 8 条输入中，减弱 H3 时有 2 条出现首选变化，减弱 H4 时有 4 条。两种选项顺序对应相同棋局，样本量有限，不能据此判定某个头总会改善棋力。实验页使用预录模型结果和实时两步搜索。QKV 页的单词元遮罩实验只在当前查询行重新归一化，两种操作对模型的影响范围不同。

## 全层注意力图谱

[打开图谱](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html)。每个格子代表一个查询头。固定一条提示词，先运行一次原模型，保存末词在 28 层、每层 16 个头上的注意力分布。随后每次只把其中一个头在所有位置的输出置零，位置与上面的缩放实验相同，再运行完整模型。8 条输入合计 8 次基线推理和 8 × 448 = 3,584 次独立干预。

使用上文固定版本的模型，在仓库根目录运行以下命令。[采集脚本](atlas.py)要求输出路径为尚不存在的 `.js` 文件。脚本核对原模型的三项分数、每行注意力之和，以及 L14 H3 和 H4 的分数与[缩放实验](../sweep-data.js)中 0% 端点的一致性。

```sh
python -B experiments/atlas.py --output runs/atlas-data.js
python -B -m unittest experiments.test_atlas
node --test tests/atlas.test.cjs
```

网页和单测读取仓库根目录的 [atlas-data.js](../atlas-data.js)。新生成的文件保存在 `runs/` 中。每条记录的 `ids` 和 `opts` 对齐原始提示词与候选坐标。层号和头号从 1 开始，展平后的行下标为 `(层号 - 1) × 16 + 头号 - 1`。

- `logits` 存放 448 组置零后的 A、B、C 分数。[网页计算](../atlas-math.js)分别对每组三项做 Softmax，再与同一输入的原始概率比较。图上的「概率变化」取三项概率差绝对值之和的一半，即总变差距离。
- `attention` 存放未干预时每个头的末词注意力行。用 Base64 解码后按小端 float32 读取，形状为 `[28, 16, 词元数]`。选择一个词元可横向比较各个头对它的权重。
- 「改选次数」统计同一个头在 8 条输入中有多少次改变了首选坐标。内置数据中，448 个头里有 141 个至少改变过一次首选，3,584 次干预中共出现 255 次改选。

| 棋局与关闭的头 | 原始首选 → 关闭后首选 | 总变差距离 | 战术结果 |
|---|---|---:|---|
| [第二局原顺序 L1 H2](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?p=2&swap=0&layer=1&head=2) | F8 → K7 | 53.31% | 白棋直接连五 |
| [第一局原顺序 L7 H11](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?p=1&swap=0&layer=7&head=11) | J8 → F7 | 58.43% | 漏防，黑棋可在 J8 连五 |
| [第一局换序 L2 H6](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?p=1&swap=1&layer=2&head=6) | F7 → I7 | 84.58% | 两种选择都漏防 |

第三个例子中的概率变化最大，白棋却始终没有挡住 J8。衡量战术效果还要看落子后的棋局。这里干预的是整个头，无法据此把改选归因于某个词元。8 条输入只覆盖 4 个局面，不能据此推断某个头对整体棋力的作用。

## 同时关闭两个注意力头

从图谱中固定选取 12 个头，两两配成 66 组。对每条输入，[采集脚本](pairs.py)先复测原模型和 12 个单头，再对每一对头同时干预，分别运行完整模型。每个头都在对应层的 `o_proj` 前对所有词元置零。对同层的 L14 H3 和 H4，脚本还在投影前检查两个向量是否同时为零。

```sh
python -B experiments/pairs.py --output runs/pairs-data.js
python -B -m unittest experiments.test_pairs
node --test tests/pairs.test.cjs
```

在仓库根目录运行，使用上文固定版本的本地模型和新的输出路径。单测读取内置的 [pairs-data.js](../pairs-data.js)，其中 `heads` 是图谱中从 0 开始的行下标。每条输入的 `logits` 按 `heads` 中的顺序依次枚举下标对 `(0, 1)、(0, 2)、…、(10, 11)`，每对保存 A、B、C 的三项分数。本次采集的 8 组原始分数和 96 组单头分数与已有记录逐值一致。

| 棋局 | 原始首选 | 只关第一个头 | 只关第二个头 | 同时关闭 |
|---|---|---|---|---|
| 第二局原顺序 | F8 | L2 H6 → F8 | L6 H3 → F8 | K7，白棋连五 |
| 第二局换序 | K7 | L14 H3 → K7 | L14 H4 → J8 | K7，白棋连五 |

8 × 66 = 528 次双头干预中，有 8 次像第一行一样，两个头单独关闭都没改选，同时关闭才改选。另有 47 次像第二行一样，至少一个头单独关闭会改选，同时关闭却恢复原始首选。首选相同也可能伴随概率变化。这些计数仅描述 4 个棋局的两种排列和选定的 12 个头，无法据此判断两个头有固定的分工。

## 运行

每次运行会写入一个新的 JSON 文件。脚本拒绝覆盖已有文件。下面的命令各自独立，输出放在项目目录之外。

```sh
python experiments/infer.py --output ../runs/original.json
python experiments/infer.py --rotate 90 --output ../runs/rotated.json
python experiments/infer.py --mirror --output ../runs/mirrored.json
python experiments/infer.py --ablate-head 14:3 --output ../runs/ablated.json
```

如需替换模型，将下方目录名改成已有本地目录。两种参数互斥。

```sh
python experiments/infer.py --embedding-model ../models/Qwen3-Embedding-0.6B --output ../runs/local-embedding.json
python experiments/infer.py --causal-model ../models/Qwen3-0.6B --output ../runs/local-causal.json
```

| 模式 | 从模型取得的分数 |
|---|---|
| `embedding` | 将最后一个输入位置的最终隐状态与 A、B、C 三个输入词向量分别作点积。这是给嵌入模型加的教学读出，模型本身没有单独的生成头。 |
| `causal` | 使用本地稠密 Qwen3 因果语言模型自带的 LM head，取下一 token 完整输出中 A、B、C 的三个 logits。支持标准 Hugging Face 权重布局，拒绝把裸嵌入模型当作生成模型。 |

两种模式都只对这三个分数作 softmax。结果是限定回答为这三个字母时的相对权重，不能解释为胜率、全词表生成概率或其他聊天模型的回答。程序会检查每个选项字母恰好是一个可追加的独立 token。

## 如何做对照

- **交换选项**。每两个相邻对象是一对。把最大 `probs` 对应的下标映射回 `opts` 再比较。例如默认第一个棋局中，J8 在原顺序里是 B，换序后是 C。
- **改变棋盘方向**。A1 在左上方，横轴 A 至 O，纵轴 1 至 15。`--rotate` 可取 0、90、180、270，方向为顺时针。`--mirror` 交换左右。组合时先旋转再镜像。棋谱和选项坐标一起变换，下棋先后与选项排列保持不变。可以比较两份文件同一下标的首选字母，也可以将坐标逆变换后再对比落点。
- **干预一个头**。`--ablate-head 14:3` 将第 14 层第 3 个查询头在所有输入位置的加权值输出置零，位置在头拼接后、输出投影 `o_proj` 前。层和头均从 1 开始编号。此操作不改模型文件。被干预层自己的注意力权重在这一步之前已经算完，因此该层的注意力图可以保持不变，后续隐状态和选项分数却可能改变。一次干预的影响只适用于相应输入与读出方式。

## 数据字段

输出是一个依次包含 8 个对象的数组。每两条对应一局，顺序和原始棋谱由 [infer.py](infer.py) 的 `CASES` 定义。

| 字段 | 含义 |
|---|---|
| `moves`、`opts`、`prompt` | 黑先白后交替的落子顺序、A/B/C 对应坐标、实际送入分词器的文字 |
| `tokens`、`ids`、`answerIds` | 输入 token 显示片段与编号、三个回答字母的编号。显示片段可带前导空格。 |
| `modelType`、`layers`、`heads`、`dim` | 读出方式、采样层号、查询头数量、隐状态维数。默认模型取第 1、14、28 层，共 16 个头、1024 维。其他深度取首层、中间层和末层。 |
| `attn` | 3 行，每行对应一个采样层。取最后一个输入位置对全部输入 token 的注意力，再对所有查询头求均值。每行之和约为 1。注意力权重本身不能证明某个 token 决定了落子。 |
| `vectors` | 4 行，每行保留最后一个输入位置的前 24 个维度。首行为初始词向量，其余三行对应采样层，最后一行经过最终归一化。计算选项时使用完整隐状态。 |
| `logits`、`probs` | 按 A、B、C 排列的原始分数与三选一归一化结果 |

## 结果核对

默认模型的第一局原排列中，A、B、C 分别对应 I7、J8、F7。实测三项约为 0.36042、0.53868、0.10090。屏蔽第 14 层第 3 个查询头后变为 0.38451、0.44176、0.17373，本例首选仍为 J8。8 个输入里共有 2 个的首选因这次干预发生变化。

本项目的示例数据使用嵌入模型。因果语言模型接口使用小型测试配置校验过，所取三项与完整输出中相应位置一致。这里没有报告预训练生成模型的棋力或实验结果。
