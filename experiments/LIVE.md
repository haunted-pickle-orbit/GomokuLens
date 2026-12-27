# 本机实时推理与逐手复盘

想先看看模型如何落子，可以直接打开[实测对局的第 14 手](https://haunted-pickle-orbit.github.io/GomokuLens/play.html?game=1&at=14&tab=qkv)。白棋在 I10 连五。打开「完整 QKV」，调换三个选项的顺序，观察首选如何从 I10 变成 D5。两次模型面对的棋盘完全相同。公开页面可以回放预录数据、打开保存的复盘，也可以在浏览器里与 Minimax 对弈。要让 Qwen 走自己的棋局，需启动本机服务。

## 启动本机对弈

先按[环境与模型](README.md#环境与模型)准备 Python 依赖和权重。默认读取本机已缓存的固定版本 Qwen3-Embedding-0.6B。项目不附带权重，启动时不会自动下载模型，无需填写 API 密钥。

Windows 可在仓库根目录双击 [start-local.cmd](../start-local.cmd)。也可以在仓库根目录打开终端，选一条命令运行。

```sh
# 使用本地缓存
python -B experiments/live.py --open-browser

# 使用已有的嵌入模型目录
python -B experiments/live.py --embedding-model ../models/Qwen3-Embedding-0.6B --open-browser

# 使用本机稠密 Qwen3 生成模型的 LM head
python -B experiments/live.py --causal-model ../models/Qwen3-0.6B --open-browser
```

看到 `Ready` 后，若浏览器没有自动打开，进入[本机 Qwen 对弈页](http://127.0.0.1:8765/play.html?qwen=1&tab=qkv)。确认标题显示「与本地 Qwen 对弈」，「本地 Qwen 三选一」已勾选。默认优先使用 CUDA，也可加 `--device cpu`。端口占用时加 `--port 8766`，并把链接中的端口改成实际端口。对弈期间保持终端开启，完成后按 Ctrl+C 停止服务。

## 下一盘，再看白棋如何决策

1. **执黑落子。** 浏览器为白方选出三个候选点，优先考虑立即获胜和阻止黑方获胜，再按攻防评分筛选。Qwen 选择三项中分数最高的落点。模型未能返回有效结果时，白棋暂不落子，可重试，或关闭 Qwen 后让搜索应对。
2. **选中一次白棋应手。** 点击轨迹中的一列，或用「上次应手」「下次应手」「自动复盘」。偶数手显示这次白棋落子前的分析，奇数手对应黑棋刚刚落子。轨迹中紫色表示模型与搜索推荐不同。两者的候选范围有差别，Minimax 每层最多考虑 12 个点。
3. **切换观察角度。** 「总览」比较三项概率，「搜索」可预览模拟路线。「QKV」展示最后一个词元的查询向量如何与各位置的键匹配，再按权重汇总值向量。「注意力」可切换 28 层、每层 16 个头。「干预」对照原始结果、单独关闭两个头中的任意一个和同时关闭两个头的结果。
4. **比较不同手数。** 在「QKV」或「注意力」中点击「固定本手」，再切到另一手。在注意力图上点击「显示变化」，可查看各个头对所选词元的权重变化。差值为当前手减去固定手，以百分点计。无法对齐词元或模型结构不匹配时，页面隐藏差值。

### 选择记录范围与保存复盘

- 展开「选择要记录的两个注意力头」，从 448 个查询头里任选两个不同的头，默认为 L14 H3 和 H4。选择对后续应手生效。用「补算本手」或「补算整局」更新已有应手的模型分析，实际棋谱保持不变。补算整局按顺序处理符合条件的白棋应手，停止后保留已完成的结果。
- 「保存复盘」下载 `gomokulens-…-review.json`，包含完整棋谱、当前位置、各手的搜索设置和已记录的模型追踪。即使进度条停在中途，也会保存后续棋谱。「打开复盘」可恢复这些数据，搜索按保存的设置重算。导入上限为 256 MB。准备「从此处继续」前可先保存，以免替换后续棋谱。
- 「棋谱 TXT」和「复制局面链接」仅传递坐标，无法恢复历史模型分数。导入奇数手的未完局时，程序会尝试让白方应手。分享链接会让收件人看见棋谱，本机地址只能在接收方运行相应服务时使用。

### 深入查看这一手

选中白棋应手，点击「完整 QKV」「21 档缩放」「全头扫描」或「66 组双头」。[示例对局](https://haunted-pickle-orbit.github.io/GomokuLens/play.html?game=1)直接加载该手的预录数据。自己的对局会在新标签页使用本机模型重新计算，分别测试原序和把原来的 B、C、A 重新标成 A、B、C 的顺序。完整实验数据单独加载，不写入复盘 JSON。全头扫描需要多次推理，建议暂停对弈后再打开，点击「停止」可中止后续请求。

如果想自行指定三项候选，让模型和算法在相同范围内选择，可在[本机对照页](http://127.0.0.1:8765/)的「本地推理」中输入棋谱 `F8 E8 G8 G7 H8 H7 I8` 和候选 `I7 J8 F7`，点击「运行本地模型」。切换「调换选项顺序」后比较坐标。候选留空时由程序预选。

## 本机接口

`GET /api/status` 返回 `ready` 和 `modelType`。后者为 `embedding` 或 `causal`。两个 POST 接口共用以下限制。

- 黑先白后，`moves` 是 1 至 221 手的奇数长度棋谱，白棋待行。棋盘为 15 路，A1 在左上角。坐标使用大写，禁止重复或越界。已成五或长连的局面无法继续。`opts` 必须是三个不同的空位。
- 请求体为 UTF-8 JSON，最多 4,096 字节。提示词最多 1,024 个词元，同时受模型上下文长度限制。一次只处理一个推理请求，模型忙时返回 HTTP 429。停止等待后，服务可能仍需完成正在处理的一批。
- 服务只绑定 IPv4 回环地址，校验浏览器的 Host 和 Origin，只提供固定的演示文件和接口。请从终端显示的 `http://127.0.0.1:端口` 访问。本机进程之间没有额外身份认证，请勿通过反向代理、端口转发或公网隧道对外提供服务。

### 单手推理与追踪

在本机页面的开发者工具中，可用以下示例同时请求常规分数、完整 QKV 和两个指定头的追踪。

```js
const position = {
  moves: ['F8', 'E8', 'G8', 'G7', 'H8', 'H7', 'I8'],
  opts: ['I7', 'J8', 'F7']
}
async function post(path, body) {
  const res = await fetch(path, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  })
  const data = await res.json()
  if (!res.ok) throw Error(data.error)
  return data
}
const probe = await post('/api/probe', {...position, qkv: true, trace: [210, 211]})
console.log(probe.probs, probe.trace?.probs, probe.qkvSkipped, probe.traceSkipped)
```

省略 `qkv` 和 `trace` 时，返回[普通记录](README.md#数据字段)。嵌入模型将末词输出与 A、B、C 三个词向量分别作点积，生成模型读取下一词元的三个分数。概率仅在三项内归一化，不能当作胜率。

**完整 QKV。** 完整矩阵最多支持 512 个词元。超过时仍可在对局侧栏跟踪末词，最多支持 1,024 个词元。可选的 `qkv` 只接受布尔值。`true` 时返回 `qkv.ids`、三个采样层号 `layers`、查询头号 `heads: [3, 4]`、共享的 `kvHead` 和头宽度 `width`。层号和头号从 1 开始。默认模型采集第 1、14、28 层，共享第 2 个 K/V 头，宽度 128。`qkv.data` 每层包含 `q3`、`q4`、`k`、`v`，形状均为 `[词元数, width]`。服务用这些向量重算并核对注意力和头输出。

**末词追踪。** 可选的 `trace` 接受两个互异整数，范围为 0 至 447，下标为 `(层号 - 1) × 16 + 头号 - 1`。例如 210、211 对应 L14 H3 和 H4。一次请求共做四次完整前向计算，返回以下数据。

| 字段 | 内容 |
| --- | --- |
| `trace.layers`、`heads`、`width`、`pair` | 28 层、每层 16 个查询头、每头 128 维，以及按请求顺序排列的两个下标 |
| `trace.attention` | 原模型末词对所有位置的注意力，形状为 `[28, 16, 词元数]` |
| `trace.rows` | 每个选定头各一组。每组 `q` 仅含末词的 128 维向量，`k` 和 `v` 各含全部词元的 128 维向量 |
| `trace.probs` | 三行 A、B、C 概率，依次为关闭第一个头、关闭第二个头、同时关闭两个头。每次在输出投影前将指定头在所有位置的输出置零 |

上述向量矩阵和 `trace.attention` 均为 Base64 编码的小端 float32 数组，最后一维连续。Q 和 K 已经过归一化和旋转位置编码。服务会核对所选两个头重建出的末词注意力是否与模型一致。

普通推理成功但额外采集不可用时，分别查看 `qkvSkipped` 或 `traceSkipped`。

| 原因 | 含义 |
| --- | --- |
| `token_limit` | 完整 QKV 限 512 个输入词元。超过此限仍可在普通推理上限内请求末词追踪 |
| `unsupported_heads` | 完整 QKV 需要 H3 和 H4 共享同一组 K、V。末词追踪和深度扫描要求 28 层、16 个查询头、每头 128 维，且查询头能按 K/V 头数整分组 |
| `unsupported_attention` | 模型使用滑动窗口注意力 |
| `capture_failed` | 末词追踪采集或校验失败，保留普通记录 |

### 分批深度扫描

`POST /api/scan` 仅接受 `moves`、`opts`、`part` 和 `start`。沿用上面的 `post` 和 `position`，以下示例返回从下标 210 开始的 32 组单头置零分数。

```js
const chunk = await post('/api/scan', {...position, part: 'atlas', start: 210})
console.log(chunk.start, chunk.logits.length, chunk.logits[0])
```

| `part` | 可用的 `start` | 每项含义 |
| --- | --- | --- |
| `atlas` | 0–447 | 按层、头顺序，独立关闭一个查询头 |
| `pairs` | 0–65 | [固定的 12 个头](pairs.py)按下标从小到大两两组合，先固定第一个头，依次遍历其后的头 |
| `sweep` | 0–41 | 先 L14 H3，后 L14 H4。每个头的保留比例从 0% 到 100%，步长 5 个百分点 |

响应含 `ids`、`opts`、`part`、`start` 和 `logits`。每批最多 32 项，每项是 A、B、C 三个原始分数。仅 `sweep` 另附 `output`，每项为缩放前的末词头输出向量，长度 128。下一批从 `start + logits.length` 开始，到达该实验总项数后停止。服务不保留批次状态。参数无效返回 HTTP 400，模型结构不支持扫描返回 HTTP 422。

## 重新采集示例与运行测试

在仓库根目录运行。第一条命令还需要 Node.js 调用网页使用的 [候选筛选函数](../lab.js)。黑方按预设坐标落子，白方每手选择模型分数最高的候选。第二条命令读取仓库根目录的 [game-sample.js](../game-sample.js)，为 7 个白方局面各采集两种顺序，生成 `deep-2.js` 至 `deep-14.js` 共 7 份文件。加 `--turn 14` 可只采集最后一手。已有输出文件不会被覆盖。

```sh
python -B experiments/trace_game.py --output runs/game-sample.js
python -B experiments/trace_scan.py --output-dir runs/deep
```

以下测试读取仓库内置数据。Python 测试使用临时回环端口，无需模型权重和 GPU。缺少 PyTorch 或 Transformers 时会跳过对应的小模型测试。

```sh
python -B -m unittest experiments.test_live
node --test tests/review.test.cjs
```
