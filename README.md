# GomokuLens

**Does the same move still look good when you rename it?** Compare a transformer’s letter scores with a two-ply game tree, then play out the disagreement.

[English demo](https://haunted-pickle-orbit.github.io/GomokuLens/?lang=en) · [中文体验](https://haunted-pickle-orbit.github.io/GomokuLens/) · [Play against search](https://haunted-pickle-orbit.github.io/GomokuLens/play.html?lang=en) · [实验复现](experiments/README.md)

![A letter probe prefers F7. Minimax finds that Black can immediately win at J8.](docs/compare.png)

## Try it in 30 seconds

1. Open **Block a four**. With reordered choices, the purple circle points to **F7**. Try A. Black wins at **J8**.
2. Reset and try C. White blocks the immediate loss. This is a defensive move, not a proof that White will win.
3. Turn off **Reorder choices**. The same position now produces **J8** from the model probe. Inspect the Chinese prompt, logits and attention maps. The interface language never changes the model input.
4. Rotate or mirror the position, or [switch off one attention head](https://haunted-pickle-orbit.github.io/GomokuLens/?lang=en&p=2&swap=0&view=3). Compare the selected points in the original coordinates.

**Offline:** download the [source ZIP](https://github.com/haunted-pickle-orbit/GomokuLens/archive/refs/heads/main.zip), extract it and open `index.html`. No build, account, GPU or API key is needed for the demo. The browser evaluates the search locally and displays recorded model runs. Imported JSON stays in your tab.

## What is measured?

| View | Input and output |
| --- | --- |
| Model | 4 positions × 2 choice orders × 4 conditions (original, rotated, mirrored, head ablation). The final token state of [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) is projected onto the input embeddings of A/B/C. A softmax over those three scores gives the displayed weights. |
| Search | White chooses among the same three moves. Black checks every legal reply unless White has already won. Scores use all 572 length-five windows. Equal scores break by column then row. |
| Play | A separate 15×15 freestyle game with depth 2–4, optional alpha-beta pruning, a 12-move shortlist per node, branch previews, undo and replay. Its candidate set differs from the lab. |

The bundled data is a **constrained embedding probe**, not a chat model’s private reasoning, win probability, or a general LLM benchmark. Layer colors are normalized separately. Attention weights alone do not explain a decision. Zeroing layer 14, head 3 changed the preferred coordinate for 2 of the 8 original inputs. This describes those inputs only.

## 五子棋决策实验

同一棋局，改变候选顺序，模型还会选同一个点吗？首局黑棋 F8 到 I8 已连四，E8 被白棋封住。打开「调换选项顺序」，试下模型选的 F7，再试搜索选的 J8，就能看到两步内的区别。

- **决策对照**可切换四个棋局、旋转、镜像和注意力头干预。首选落点会映射回原棋盘，便于比较。
- **人机对弈**可调深度、开关剪枝，查看候选路线，退回历史局面重新落子。
- **本地实验**支持用自己的稠密 Qwen3 生成模型计算三个候选字母的分数，在页面底部导入实验文件。内置样本来自嵌入版，三选一概率不等于胜率。

## Reproduce and test

[Experiment guide](experiments/README.md) · [Python source](experiments/infer.py) · [Bundled observations](samples.js)

With a local Qwen3 checkpoint, run the optional Python experiment from the repository root. The full model stays on your computer.

```sh
python -m pip install -r experiments/requirements.txt
python experiments/infer.py --causal-model ../models/Qwen3-0.6B --output runs/local.json
```

Open **Import a local experiment** to inspect the resulting eight records. For the bundled embedding experiment, use the pinned checkpoint described in the guide. Test the JavaScript implementation with Node.js 20+.

```sh
node --test tests/lens.test.cjs tests/play.test.cjs
```

Design references: [Transformer Explainer](https://poloclub.github.io/transformer-explainer/), [ChessformerLens](https://github.com/chessformer-lens/chessformer_lens) and [Berkeley CS188 · Minimax](https://inst.eecs.berkeley.edu/~cs188/textbook/games/minimax.html).
