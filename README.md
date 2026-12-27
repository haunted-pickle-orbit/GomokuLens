# GomokuLens

**One board, two decisions.** A transformer picks F7. A short search finds J8. Try either move and see which one lets Black win immediately.

[English demo](https://haunted-pickle-orbit.github.io/GomokuLens/?lang=en) · [中文体验](https://haunted-pickle-orbit.github.io/GomokuLens/) · [Play against search](https://haunted-pickle-orbit.github.io/GomokuLens/play.html?lang=en) · [实验复现](experiments/README.md)

**v0.8** · [Replay a 14-move game](https://haunted-pickle-orbit.github.io/GomokuLens/play.html?game=1&at=2&tab=qkv&lang=en) · [逐手看 QKV](https://haunted-pickle-orbit.github.io/GomokuLens/play.html?game=1&at=2&tab=qkv) · [本机实战和复盘说明](experiments/LIVE.md)

Pin move 2 in **QKV**, then advance to move 4. The period before the options shifts from token #43 to #47. In layer 14, head 4, its attention weight rises from 13.04% to 17.45%. Try the same comparison on the **Heads** map, then open **Ablate** to see whether removing a head changes the move. These weights describe how the final token reads the prompt. A change in weight alone does not establish a change in the decision.

Each of the seven White turns opens a full QKV matrix, 21 output levels for two heads, 448 individual ablations and 66 joint ablations, in both option orders. On [move 14](https://haunted-pickle-orbit.github.io/GomokuLens/index.html?game=14&swap=0&lang=en), White wins with I10. Rotating the options changes the model's choice to D5.

![A letter probe prefers F7. Minimax finds that Black can immediately win at J8.](docs/compare.png)

**v0.7** · [Compare two heads](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?pair=1&lang=en) · [双头对照](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?pair=1) · [Explore all 448 heads](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?lang=en) · [注意力图谱](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html) · [Scale a head](https://haunted-pickle-orbit.github.io/GomokuLens/sweep.html?lang=en&p=2&swap=0&head=4&keep=60) · [注意力头干预实验](https://haunted-pickle-orbit.github.io/GomokuLens/sweep.html?p=2&swap=0&head=4&keep=60)

[Compare heads](https://haunted-pickle-orbit.github.io/GomokuLens/?lang=en&pair=1&qi=69&kj=0&dim=51&layer=1&omit=1#qkv) · [双头遮罩实验](https://haunted-pickle-orbit.github.io/GomokuLens/?pair=1&qi=69&kj=0&dim=51&layer=1&omit=1#qkv) · [Inspect Q, K and V](https://haunted-pickle-orbit.github.io/GomokuLens/?lang=en#qkv) · [中文 QKV 实验](https://haunted-pickle-orbit.github.io/GomokuLens/#qkv) · [Explore all 32 runs](https://haunted-pickle-orbit.github.io/GomokuLens/?lang=en#results) · [Take over as Black after F7](https://haunted-pickle-orbit.github.io/GomokuLens/play.html?lang=en&moves=F8,E8,G8,G7,H8,H7,I8,F7) · [Run a local Qwen opponent](experiments/LIVE.md)

## Try it in 30 seconds

1. Open **Block a four**. With reordered choices, the purple circle points to **F7**. Try A. Black wins at **J8**.
2. Reset and try C, or press **Compare lines** to replay both branches. White blocks the immediate loss. This is a defensive move, not a proof that White will win.
3. Turn off **Reorder choices**. The same position now produces **J8** from the model probe. Inspect the Chinese prompt, logits and attention maps. The interface language never changes the model input.
4. Rotate or mirror the position, or [switch off one attention head](https://haunted-pickle-orbit.github.io/GomokuLens/?lang=en&p=2&swap=0&view=3). Compare the selected points in the original coordinates.

**Offline:** download the [source ZIP](https://github.com/haunted-pickle-orbit/GomokuLens/archive/refs/heads/main.zip), extract it and open `index.html`. No build, account, GPU or API key is needed for the demo. The browser evaluates the search locally and displays recorded model runs. Imported JSON stays in your tab.

## Can removing two heads reveal a winning move?

[Try the four trials](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?pair=1&lang=en&reply=1). At this position, playing K7 gives White five in a row. Select each row to replay the move, then use **Show win** to check the line.

| Heads turned off | K7 | F8 | J8 | Top pick |
| --- | ---: | ---: | ---: | --- |
| Neither | 27.17% | 47.85% | 24.99% | F8 |
| L2 H6 | 2.07% | 97.81% | 0.12% | F8 |
| L6 H3 | 25.75% | 47.84% | 26.41% | F8 |
| Both | **51.30%** | 46.56% | 2.14% | **K7** |

The joint probabilities come from a separate forward pass. The [missed block](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?pair=1&lang=en&p=3&swap=1&layer=4&head=4&layer2=14&head2=3&reply=1) shows the opposite outcome. Both single trials keep H8, but removing both heads changes White's move to I8. Black then wins at H8.

Compare the separate effects of any two of the 448 heads. The joint grid covers the 66 unordered pairs of 12 selected heads. Among the 528 measured pairs and inputs, 8 switched only when both heads were removed and 47 returned to the original pick after at least one single-head switch. Select a token to compare its original attention weights, or export all four distributions as CSV. [Reproduce the joint trials](experiments/README.md#同时关闭两个注意力头).

## Does a high attention weight mean a head decides the move?

[Compare two heads on the same token 五](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?lang=en&p=1&swap=0&layer=28&head=3&mode=token&token=0). Click **L28 H3** and **L7 H11** above the map. Both buttons select the same board, prompt and token. Each test zeroes one whole head before the output projection, at every token position.

| Head | Original attention to 五 | Shift in A/B/C probabilities | White's move |
| --- | ---: | ---: | --- |
| L28 H3 | 99.80% | 0.86% | J8 → J8, still blocks |
| L7 H11 | 29.59% | 58.43% | J8 → F7, Black wins at J8 |

**Shift** is total variation distance, half the sum of the three absolute probability changes. The heatmap shows the 28 layers as rows and 16 heads as columns. A dot marks a changed move on the selected input. Click any prompt token to compare its original attention weights across heads. Switch to **Shift** to see how removing each head affects the final readout.

Across four boards and two choice orders, 255 of 3,584 single-head interventions changed the top choice. Of the 448 heads, 141 caused at least one switch. The experiment measures the effect of removing entire heads on these eight inputs. It cannot isolate the contribution of a specific token or establish overall playing strength. [Reproduce the atlas](experiments/README.md#全层注意力图谱).

## Can turning down a head change the move?

[Open the winning example](https://haunted-pickle-orbit.github.io/GomokuLens/sweep.html?lang=en&p=2&swap=0&head=4&keep=60) and toggle **Before switch** and **After switch**. At 65% retention, layer 14 head 4 leads to F8. At 60%, K7 takes the lead and completes five white stones. [Try a different board](https://haunted-pickle-orbit.github.io/GomokuLens/sweep.html?lang=en&p=1&swap=0&head=4&keep=65). Lowering the same head from 70% to 65% loses the only block at J8.

Each dot is a separate model run. The experiment scales one head’s output at every token just before the layer’s output projection, then runs the remaining layers. Across four positions, two option orders and two heads, 6 of 16 series change the preferred move at least once. These examples do not establish a general effect on playing strength.

Select a chart point to inspect its scores, show the best search reply or play on as Black. Click a dimension of the output strip to trace its original QKV calculation. Download all 21 samples for a series as CSV. [Reproduction and interpretation](experiments/README.md#注意力头输出干预).

## Follow one attention weight

[Open layer 14, head 3](https://haunted-pickle-orbit.github.io/GomokuLens/?lang=en&layer=1&head=3&qi=69&kj=55#qkv). The final colon attends to the period following the instruction with **23.89%** of the row’s weight. Switch to **H4**. Both heads use the same keys and values, but a different query changes the weight to **14.02%**. Select **Try a future key** to see a masked weight fall to zero.

[![Interactive query and key selection, causal attention map and per-dimension value contributions](docs/qkv.png)](https://haunted-pickle-orbit.github.io/GomokuLens/?lang=en#qkv)

Click a matrix cell or use the arrow keys. Rows select queries, columns select keys and values. Click a colored strip to trace one dimension through the dot product and weighted sum. The browser recomputes attention from recorded float32 vectors for layers **1, 14, 28** and heads **3, 4**, loading one position at a time. [Reproduce the captures](experiments/README.md#复现-qkv).

### Why can removing a positive contribution increase the output?

[Mask the first token 五 in just one row](https://haunted-pickle-orbit.github.io/GomokuLens/?lang=en&pair=1&qi=69&kj=0&dim=51&layer=1&omit=1#qkv). At layer 14, both heads give that token a positive weight. Its shared value in dimension 51 is **0.52829**. Removing it raises H3’s weighted mean from **1.43800 to 1.53903** and lowers H4’s from **0.46911 to 0.43778**. The value sits between the two original means. The remaining weights are normalized again.

Choose **Contribution** to compare signed terms, or click **Largest output gap** to find the dimension where the two outputs differ most. Copy a link to revisit an exact selection. This experiment holds Q, K and V fixed and recomputes the selected attention row only. It does not predict how the final move would change.

## Play against a local model

The public demo uses recorded model runs and live browser search. With a local Qwen3 checkpoint you can also let a model play White. After [setting up the Python dependencies and model](experiments/README.md), run:

```sh
python experiments/live.py --open-browser
```

On Windows, double-click `start-local.cmd`. The board opens with **Local Qwen · 3 choices** and **QKV** selected. A tactical heuristic proposes three legal moves, the model picks one, and Minimax computes an independent reference move. Use **Save review** to keep the whole game and its recorded traces in a JSON file. **Open review** restores the current turn and lets you play back the rest. The larger experiments run on demand in separate tabs. The lab compares the three moves using two plies, so its search reference can differ from the adjustable in-game search. The local service listens on 127.0.0.1. If inference fails, you can retry or explicitly switch back to search.

<details>
<summary>See a live local game with the embedding model</summary>

![Live Qwen predicts F7 and Minimax predicts J8 after seven moves.](docs/local-play.png)

Here the shortlist is J8, K8, F7. The lab’s bundled example uses a different shortlist. Compare probabilities only for identical prompts.
</details>

## What is measured?

| View | Input and output |
| --- | --- |
| Model | 4 positions × 2 choice orders × 4 conditions (original, rotated, mirrored, head ablation). The final token state of [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) is projected onto the input embeddings of A/B/C. A softmax over those three scores gives the displayed weights. |
| Search | White chooses among the same three moves. Black checks every legal reply unless White has already won. Scores use all 572 length-five windows. Equal scores break by column then row. |
| Play | A separate 15×15 freestyle game with depth 2–4, optional alpha-beta pruning, a 12-move shortlist per node, branch previews, undo and replay. Its candidate set differs from the lab. |

The bundled data is a **constrained embedding probe**, not a chat model’s private reasoning, win probability, or a general LLM benchmark. Layer colors are normalized separately. Attention weights alone do not explain a decision. Zeroing layer 14, head 3 changed the preferred coordinate for 2 of the 8 original inputs. This describes those inputs only.

## 五子棋决策实验

同一棋局，改变候选顺序，模型还会选同一个点吗？首局黑棋 F8 到 I8 已连四，E8 被白棋封住。打开「调换选项顺序」，试下模型选的 F7，再试搜索选的 J8，就能看到两步内的区别。

- **决策对照**可以逐步演示分歧，点击词元观察不同层的注意力变化。可切换四个棋局、旋转、镜像和注意力头干预。首选落点会映射回原棋盘，便于比较。
- **[QKV 交互图](https://haunted-pickle-orbit.github.io/GomokuLens/#qkv)** 可点选矩阵的行和列，核对 128 维向量的点积、缩放、因果遮罩、Softmax 权重和 V 的加权和。切换 H3 和 H4，可以固定 K、V，只观察不同 Q 带来的变化。
- **[双头对比](https://haunted-pickle-orbit.github.io/GomokuLens/?pair=1&qi=69&kj=0&dim=51&layer=1&omit=1#qkv)** 把 H3 和 H4 画在相同刻度上。选中「五」并遮掉它，观察两个头的输出如何向不同方向变化。切换到「对输出的贡献」可查看每个词元的正负贡献。
- **[干预实验](https://haunted-pickle-orbit.github.io/GomokuLens/sweep.html?p=2&swap=0&head=4&keep=60)** 可以拖动滑块改变一个注意力头的输出保留比例，逐档回放完整模型实测结果，观察首选和棋局的变化。点击「回到改选前」和「跳到改选点」比较相邻的两个采样点。[再看漏防的例子](https://haunted-pickle-orbit.github.io/GomokuLens/sweep.html?p=1&swap=0&head=4&keep=65)。
- **[注意力图谱](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?p=1&swap=0&layer=28&head=3&mode=token&token=0)** 把 28 层、每层 16 个头放在一张图里。依次点上方的 L28 H3 和 L7 H11，比较两个头对「五」的权重，再看关闭整个头后，白棋是否还会挡住 J8。四个棋局各两种选项顺序，共 3,584 次单头干预，其中 255 次改变首选。可以导出 CSV，或[查看采集和计算方法](experiments/README.md#全层注意力图谱)。
- **[双头对照](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?pair=1&reply=1)** 把原模型、单独关闭各头、同时关闭两个头的结果放在同一屏。选中第二局示例，单关 L2 H6 或 L6 H3 都选 F8，一起关才选 K7 连五。再试[一起关才漏防](https://haunted-pickle-orbit.github.io/GomokuLens/atlas.html?pair=1&p=3&swap=1&layer=4&head=4&layer2=14&head2=3&reply=1)。可从 448 个头中任选两个对照单关结果，联合关闭限定在 12 个头的 66 种组合。数据均来自独立推理。
- **[逐手复盘](https://haunted-pickle-orbit.github.io/GomokuLens/play.html?game=1&at=2&tab=qkv)** 在第 2 手点击「固定本手」，再点「下次应手」。切换 QKV、注意力、干预和搜索，观察同一局棋中的变化。选中任一白棋应手，可展开两种选项顺序的完整实验。
- **[人机对弈](experiments/LIVE.md)** 本机可边下边记录，选择两个头跟踪，或导入已有棋谱后补算。用「保存复盘」保留棋谱和已记录的模型数据。全头扫描等较大的实验单独按需计算。公开页可打开复盘 JSON，也可直接和搜索算法对弈。
- **本地实验**支持用自己的稠密 Qwen3 生成模型计算三个候选字母的分数，在页面底部导入实验文件。内置样本来自嵌入版，三选一概率不等于胜率。

准备好本机依赖和权重后，Windows 双击 `start-local.cmd`，勾选「本地 Qwen 三选一」。你执黑，模型执白。点击「分析此局」，可以把白棋落子前的棋盘带回实验页。公开网页只运行本地搜索、展示预录模型数据。详见[本机实时推理](experiments/LIVE.md)。

## Reproduce and test

[Experiment guide](experiments/README.md) · [Python source](experiments/infer.py) · [Bundled observations](samples.js)

With a local Qwen3 checkpoint, run the optional Python experiment from the repository root. The full model stays on your computer.

```sh
python -m pip install -r experiments/requirements.txt
python experiments/infer.py --causal-model ../models/Qwen3-0.6B --output runs/local.json
```

Open **Import a local experiment** to inspect the resulting eight records. For the bundled embedding experiment, use the pinned checkpoint described in the guide. Test the JavaScript implementation with Node.js 20+.

```sh
node --test tests/lens.test.cjs tests/play.test.cjs tests/lab.test.cjs tests/qkv.test.cjs tests/head-compare.test.cjs tests/sweep.test.cjs tests/atlas.test.cjs tests/pairs.test.cjs
python -B -m unittest discover -s experiments
python experiments/compare.py --csv runs-summary.csv
```

Design references: [Transformer Explainer](https://poloclub.github.io/transformer-explainer/), [ChessformerLens](https://github.com/chessformer-lens/chessformer_lens) and [Berkeley CS188 · Minimax](https://inst.eecs.berkeley.edu/~cs188/textbook/games/minimax.html).
