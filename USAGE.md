# 📘 Acorn 使用手册

> 从 3 行代码到真实大模型，一份讲清楚。

## 💬 和本地 AI 聊天（最常用）

```bash
# 交互式聊天室（自动选模型, 默认静音模式——风扇不转）
python examples/chat.py

# 指定 8B 模型（推荐, 聪明但慢）
python examples/chat.py --model 8b

# 全速模式（风扇起飞）
python examples/chat.py --model 8b --eco turbo

# 带系统提示词（设定 AI 人设）
python examples/chat.py --model 8b --system "你是一个简洁的技术助手"
```

聊天中的命令：

```
/new        开新对话           /eco whisper   切静音档
/eco turbo  切全速档           /spec          投机解码开关
/info       查看状态           /exit          退出
```

Python API 多轮对话（跨轮 KV Cache 复用，历史不重算）：

```python
import acorn
from acorn.session import ChatSession

m = acorn.load("models/Qwen3-8B/qwen3.acorn",
               tokenizer_path="models/Qwen3-8B/tokenizer.json",
               kv_cache_kind="int8", ctx=2048, eco="whisper")
sess = ChatSession(m, system="你是一个简洁的助手")
for chunk in sess.send("你好，介绍一下自己", max_tokens=200):
    print(chunk, end="", flush=True)
```

## 安装

```bash
# 零依赖核心 —— 纯 Python 标准库即可运行（autograd / 训练 / TinyGPT / 打包 / 量化）
pip install acorn-llm

# 真实模型（Qwen/LLaMA）路径需要 NumPy（推荐）:
pip install 'acorn-llm[fast]'

# 可选极致加速（有 gcc/cl 时自动编译原生 AVX2 内核, 无需任何操作）
pip install 'acorn-llm[fast,gpu]'
```

> **依赖边界（诚实说明）**：零依赖核心覆盖 autograd / 训练引擎 / TinyGPT /
> 打包 / 量化 / 内核编译；**真实模型路径（LLaMA/Qwen 推理、转换、`acorn serve`）
> 需要 NumPy**。缺 NumPy 时会直接提示 `pip install 'acorn-llm[fast]'`。

## 30 秒：训练你自己的模型

```python
import acorn

model = acorn.train(steps=200)              # 训练（内置语料）
acorn.pack(model, "my.acorn")               # INT4 量化打包（8x 压缩）
m = acorn.load("my.acorn")                  # 加载（压缩态常驻）
print(m.generate("Acorn: ", 90, temperature=0.7, top_k=4))
```

## 5 分钟：跑真实大模型（Qwen3-8B / Qwen2.5 等）

```bash
# 1) 下载（ModelScope, 国内直连）
curl -L -o models/qwen/model.safetensors --create-dirs \
  "https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-0.5B-Instruct/repo?FilePath=model.safetensors"
curl -L -o models/qwen/tokenizer.json --create-dirs \
  "https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-0.5B-Instruct/repo?FilePath=tokenizer.json"

# 2) 转换为 Acorn INT4 格式（一次性）
python -m acorn convert --src models/qwen/model.safetensors --out models/qwen/qwen.acorn \
  --layers 24 --dim 896 --heads 14 --kv-heads 2 --ffn 4864 --vocab 151936

# 3) 对话！
python -m acorn run-llama --model models/qwen/qwen.acorn \
  --tokenizer models/qwen/tokenizer.json --prompt "给我讲个笑话" --stream
```

多分片大模型（如 Qwen3-8B 的 5 个 safetensors 分片）：

```python
from acorn import llama as llama_mod
from acorn.shard import convert_sharded
cfg = llama_mod.LlamaConfig(vocab_size=151936, hidden_size=4096,
    num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8,
    intermediate_size=12288, rope_theta=1000000.0, qk_norm=True)
convert_sharded("models/Qwen3-8B", "models/Qwen3-8B/qwen3.acorn", cfg)
# RAM 峰值 <1GB —— 16GB 内存机器可转换 16.4GB 模型
```

## ⚡ 1 分钟：装完即用（不用懂格式）

```bash
# 1) 看有哪些模型（国内直连 ModelScope）
acorn pull --list

# 2) 下载 + 自动转成 .acorn（一步到位）
acorn pull Qwen2.5-0.5B-Instruct        # 约 1GB -> 262MB .acorn

# 3) 直接问一句（本地推理，自动套对话模板）
acorn say "用一句话介绍杭州"
# -> 山水城韵，繁华之地。

# 4) 或者打开浏览器界面（零外链、断网可用）
acorn serve --model-dir models/Qwen2.5-0.5B-Instruct   # http://127.0.0.1:11435/
```

没模型时 `acorn` 不会只丢一句英文报错，而是给出上面这 3 步。

## 🐿️ 2 分钟：把模型变小（越小越好）

```bash
# 剪 20% 的 FFN 神经元（激活感知打分），并打印质量报告
python -m acorn shrink --model models/qwen/qwen.acorn \
  --out models/qwen/qwen-small.acorn --prune-ffn 0.2 --report

# 只想知道"能压到多少": 给个目标体积, 工具自动搜方案
python -m acorn shrink --model models/qwen/qwen.acorn \
  --out models/qwen/qwen-small.acorn --target-mb 200
```

输出就是**另一个正常的 `.acorn`**，照常加载：

```bash
python -m acorn run-llama --model models/qwen/qwen-small.acorn \
  --tokenizer models/qwen/tokenizer.json --prompt "你好" --stream
```

实测（Qwen2.5-0.5B，249.1 MB 基线，困惑度 154.0；下表就是上面命令的输出）：

| 剪枝 | 体积 | 省 | 困惑度 | 变化 |
|---|---|---|---|---|
| 10% | 233.3 MB | 6% | 194.4 | +26% |
| 20%（推荐） | 217.6 MB | 13% | 230.7 | +50% |
| 25%（激进） | 209.7 MB | 16% | 280.6 | +82% |

- 默认用**激活感知打分**（`E[|act_j|]×‖down_j‖`）；`--score weight` 是纯权重幅度，
  实测是灾难，别用。
- `--report` 会打印困惑度 / KL / top1 一致率，**数字可复现**（内置校准语料）。
- 校准句数越多排序越准：`--calib 32` 可加大校准集（同剪枝比例质量更好）。
- 丢层（`--drop-layers N`）在小模型上很贵，谨慎用。

## API 速查

| API | 用途 |
|---|---|
| `acorn.train(steps=, corpus=)` | 训练 TinyGPT（支持 LoRA：先 `lora.inject_lora`） |
| `acorn.pack(model, path)` | INT4 量化打包（自动嵌入表/gather/投影融合） |
| `acorn.load(path, tokenizer_path=, kv_cache_kind="int8", ctx=, eco=)` | 加载（自动按架构分派） |
| `m.generate_chat(prompt, ...)` | 对话式生成（自动模板+重复惩罚+停止序列） |
| `m.generate_stream(...)` / `m.generate(...)` | 生成（token 级流式） |
| `ChatSession(m).send(text)` | 多轮对话（跨轮 KV 复用） |
| `m.set_eco("whisper")` | 能效档位切换（静音/甜点/全速） |
| `acorn.load_streaming(path, max_resident_layers=2)` | 层流式加载（内存省 19x） |
| `acorn.bench(m)` | 性能基准（吞吐/带宽/规模外推） |
| `acorn.autobit` / `acorn.prune` | 混合位宽量化 / 结构化剪枝 |
| `acorn.llama.convert_safetensors(...)` / `acorn.shard.convert_sharded(...)` | 真实模型转换器 |
| `acorn.load(path, device="cuda")` | 走 GPU int4 路径（int4 权重常驻显存） |
| `acorn.gpu_int4.info()` | GPU int4 内核状态（设备 / CC / 工具链） |
| `acorn.server.main(["--model-dir", "..."])` | 起本地 OpenAI 兼容 API 服务 |

## CLI 速查

```bash
python examples/chat.py                            # ★ 本地聊天室
python -m acorn serve --model-dir ./models/Qwen2.5-0.5B   # ★ 本地 OpenAI 兼容 API
python -m acorn train  --steps 200 --out m.acorn   # 训练+打包
python -m acorn run    --model m.acorn --stream    # TinyGPT 推理
python -m acorn convert --src X.safetensors --out X.acorn ...  # 真实模型转换
python -m acorn run-llama --model X.acorn --tokenizer tok.json # 真实模型对话
python -m acorn bench  --model m.acorn             # 基准（含内核状态/外推）
python -m acorn lora   --model m.acorn --corpus my.txt --steps 150  # LoRA 微调
```

## 🌐 本地 API（Ollama 风格）

```bash
python -m acorn serve --model-dir ./models/Qwen2.5-0.5B --port 11435
python -m acorn serve --model-dir ./models/Qwen3-8B --auto-convert --eco turbo
```

| 端点 | 方法 | 说明 |
|---|---|---|
| `/v1/chat/completions` | POST | 对话，`"stream": true` 返回 SSE 增量 |
| `/v1/completions` | POST | 文本补全 |
| `/v1/models` | GET | 模型列表 |
| `/health` | GET | 健康检查 |
| `/api/show` | POST | Acorn 扩展：常驻内存 / 位宽 / 内核 / 档位 |

```bash
curl http://127.0.0.1:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

纯标准库实现，零额外依赖；默认 `whisper` 静音档。

## 🔥 GPU int4 路径

```bash
python -m acorn chat --model-dir ./models/Qwen2.5-0.5B --gpu    # TUI 走 GPU
python -m acorn serve --model-dir ./models/Qwen2.5-0.5B --gpu   # API 走 GPU
```

- 需要 `pip install acorn-llm[gpu]`（PyTorch 仅为**提供 NVRTC 运行时与驱动绑定**，不用于算子）
- **不需要安装 CUDA Toolkit**：内核用 wheel 自带的 `nvrtc64_*.dll` 运行时编译 PTX
- int4 权重直接住显存（0.5 B/参数；0.5B 模型 249 MB）
- 数值与 CPU int4 路径一致（prefill+decode logits rel ≤ 1.4e-5，top-1 相同）
- ⚠️ 显存不够会失败：8B 模型 int4 需 4.10 GB，P620 只有 4GB → 装不下

## 空间/速度/静音调优菜单（按需叠加）

| 手段 | 效果 | 用法 |
|---|---|---|
| INT4 量化 | 权重 ÷8 | 默认开启 |
| KV int8 | 长上下文 KV ÷4 | `load(..., kv_cache_kind="int8")` |
| **eco 静音** | **同速省电、风扇不转** | `load(..., eco="whisper")` 或 `m.set_eco()` |
| 层流式 | 常驻 ÷19（吞吐换） | `acorn.load_streaming(path)` |
| AutoBit | 同体积质量 ↑87% | `convert(..., autobit={...}, model=...)` |
| 剪枝+稀疏 | 字节 ÷2、加速 x1.6 | `acorn.prune.prune_ffn(...)` |
| 投机解码 | 有效 tok/s ↑1.3-1.7x | `generate_chat(..., speculative=True)` |

## 🎓 训练模型（三种路径，按需选用）

### 路径 A：从零训练 TinyGPT（练手 / 理解全链路）

```python
import acorn

# 内置语料或自己的文本
model = acorn.train(corpus=open("my_novel.txt", encoding="utf-8").read(),
                    steps=300, batch_size=12, ctx=64)
acorn.pack(model, "mymodel.acorn")          # INT4 打包
m = acorn.load("mymodel.acorn")
print(m.generate("第一章", 200, temperature=0.8))
```

CLI 同款：`python -m acorn train --corpus my.txt --steps 300 --out m.acorn`

训练引擎：自研 autograd（13 种可微节点）+ AdamW + warmup/余弦调度 + 梯度裁剪。

### 路径 B：LoRA 轻量微调（只训 ~25% 参数）

```python
import acorn
from acorn import lora

model = acorn.train(steps=100)               # 或加载已有 TinyGPT
lora.inject_lora(model, rank=8)              # 冻结基座 + 注入适配器
acorn.train(model=model, corpus="新领域文本...", steps=60)
lora.merge_lora(model)                       # 合并回稠密权重
acorn.pack(model, "tuned.acorn")             # 打包部署
```

CLI 同款：`python -m acorn lora --model m.acorn --corpus my.txt --steps 150`

### 路径 C：微调真实大模型（诚实说明现状）

- **0.5B 级**（本机可跑）：`acorn.to_trainable(acorn.load(...))` → LoRA 流程同 B
- **8B 级**：fp32 反量化需 32GB 内存 —— 本机不可行；LLaMA 路径的 autograd
  接线是路线图项（M2），当前 LLaMA 前向是数值推理路径，不进 autograd 图

### 训练相关 API 速查

| API | 说明 |
|---|---|
| `acorn.train(model=, corpus=, steps=, batch_size=, ctx=, lr=)` | 训练循环（含调度/裁剪） |
| `lora.inject_lora(model, rank=, alpha=)` | 冻结基座 + 注入适配器 |
| `lora.merge_lora(model)` | 合并适配器（可继续全参训练或打包） |
| `lora.stats(model)` | 可训练参数占比统计 |
| `acorn.prune.prune_ffn(params, layers, ratio)` | FFN 神经元剪枝（配合稀疏内核） |

## 性能预期（实测参考）

| 场景 | 数字 |
|---|---|
| Qwen2.5-0.5B INT4（whisper 静音档） | 10+ tok/s，风扇几乎不转 |
| Qwen3-8B INT4 | 1.7-2.2 tok/s（纯 CPU，4.1GB 常驻） |
| 7B 规格 INT4 | 4.7 tok/s（带宽已达机器上限 72%） |
| 长上下文 KV (int8) | 内存 = fp32 的 28% |
| 层流式 7B | 常驻 154MB（4GB 内存设备可跑） |
