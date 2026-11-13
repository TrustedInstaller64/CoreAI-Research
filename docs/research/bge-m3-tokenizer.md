# BGE-M3 tokenizer、special tokens 与 padding 契约

状态：静态文件 + 本机实测（2026-11-11）。未下载主权重、未运行模型。
来源：`BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181`；实测环境 transformers 5.12.1 / tokenizers 0.22.2 / sentencepiece 0.2.1（项目 venv），HF v4.33.0 源码对照。

## 1. 结论摘要

| 项目 | 值 |
| --- | --- |
| tokenizer 类型 | XLM-R SentencePiece **Unigram**（不是 BPE，尽管文件名是 `sentencepiece.bpe.model`） |
| SP 原生词表 | 250,000 pieces；`model_type=1`（UNIGRAM） |
| HF 词表 | **250,002**（新增 `<pad>`、`<mask>`） |
| `<s>` | id 0；同时是 BOS 与 CLS |
| `<pad>` | id 1 |
| `</s>` | id 2；同时是 EOS 与 SEP |
| `<unk>` | id 3 |
| `<mask>` | id 250001 |
| 普通 piece id | **HF id = SP piece id + 1**（HF 4..250000 对应 SP 3..249999） |
| 单句格式 | `<s> X </s>`；空串也输出 `[0, 2]` |
| token_type_ids | 模型 `type_vocab_size=1`，全部为 0；HF 默认**不返回**该字段 |
| 最大长度 | 8192（**含** special tokens，内容最多 8190） |
| padding | 右侧（right），pad id=1，attention_mask=0；无 pad_to_multiple_of |
| 截断 | 右侧（right），保留开头与末尾 `</s>`；`max_length>8192` 不会自动硬截断，只告警 |
| 归一化 | `nmt_nfkc`（Precompiled charsmap）+ Metaspace(`▁`, add_prefix_space) + 合并空白；不做小写化 |
| OOV | 无 byte fallback；未知字符 → `<unk>`(3) |

## 2. 文件与哈希

| 文件 | 大小(B) | SHA-256 |
| --- | --- | --- |
| `sentencepiece.bpe.model` | 5,069,051 | `cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865` |
| `tokenizer.json` | 17,098,108 | `21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08` |
| `tokenizer_config.json` | 444 | `a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4` |
| `special_tokens_map.json` | 964 | `8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835` |

文件保存在 [hf-config/](../../research-evidence/bge-m3-2026-11-11/hf-config/)；完整清单见 `SHA256SUMS`。
实测快照：[tokenizer-probe.json](../../research-evidence/bge-m3-2026-11-11/tokenizer-probe.json)。

## 3. 词表与 ID 映射（Swift 实现的关键）

SentencePiece proto 实测：

- 250,000 个 piece；类型直方图 = 1 个 UNKNOWN + 2 个 CONTROL + 249,997 个 NORMAL；无 BYTE 类型（**无 byte fallback**）。
- SP 原生 special：`<unk>`=0、`<s>`=1、`</s>`=2；`<pad>`、`<mask>` 不在 SP proto 中。
- 归一化器：name=`nmt_nfkc`，带 precompiled charsmap；`add_dummy_prefix=1`、`remove_extra_whitespaces=1`、`escape_whitespaces=1`。

HF 映射规则（transformers v4.33 `XLMRobertaTokenizer` 源码，见快照）：

```python
fairseq_tokens_to_ids = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
fairseq_offset = 1
fairseq_tokens_to_ids["<mask>"] = len(sp_model) + fairseq_offset   # 250000 + 1
# 普通 token: id = sp_model.PieceToId(token) + 1（PieceToId 返回 0 时用 unk=3）
```

本机逐项验证（sentencepiece + tokenizers 同时加载）：

| piece | SP id | 规则 → HF id | 实测 HF id |
| --- | --- | --- | --- |
| `,` | 3 | 4 | 4 |
| `▁` | 5 | 6 | 6 |
| `▁Hello` | 35377 | 35378 | 35378 |
| `▁world` | 8998 | 8999 | 8999 |
| `你好` | 124083 | 124084 | 124084 |
| `稣`（最后一个普通 piece） | 249999 | 250000 | 250000 |
| `<mask>` | — | 250001 | 250001 |

实现要点：

1. **不要直接使用 SP 原生 id**。Swift 若自己解析 `sentencepiece.bpe.model`，必须按上表做 +1 偏移并对 5 个 special 单独映射；否则所有普通 token 都会错位 1，且 `<s>/<pad>/</s>` 会与 SP 的 `<unk>/<s>/</s>` 冲突。
2. 也可以直接使用 `tokenizer.json` 的 `model.vocab`：它是 **HF id 顺序**的 `[piece, score]` 列表（250002 项），可免去偏移；分数与 SP proto 完全一致（已抽查 `,`、`▁`、`▁Hello`、`稣`）。
3. `tokenizer.json` 的 `model.type` 为 `Unigram`，需要按 Unigram Viterbi 解码（log score 最大化），不是 BPE 合并规则。

## 4. 文本处理 pipeline（NFKC + Metaspace）

实测行为（fast tokenizer，即 FlagEmbedding 实际使用的路径）：

| 输入 | tokens | ids | 说明 |
| --- | --- | --- | --- |
| `""` | `<s> </s>` | `[0, 2]` | 空串只有两个 special |
| `" "` | `<s> </s>` | `[0, 2]` | 纯空白被移除 |
| `"Hello world"` | `<s> ▁Hello ▁world </s>` | `[0, 35378, 8999, 2]` | 不做小写化 |
| `"你好，世界"` | `<s> ▁ 你好 , 世界 </s>` | `[0, 6, 124084, 4, 3221, 2]` | 无空格文本前会产生单独的 `▁`(6) |
| `"  multiple   spaces "` | `<s> ▁multiple ▁space s </s>` | `[0, 48716, 32628, 7, 2]` | 连续空白合并、首尾空白去除 |
| `"a\nb\tc"` | `<s> ▁a ▁b ▁c </s>` | `[0, 10, 876, 501, 2]` | 换行/制表符归一为空格 |
| `"ſ"` | `<s> ▁s </s>` | `[0, 91, 2]` | NFKC：ſ → s |
| `"①"` | `<s> ▁1 </s>` | `[0, 106, 2]` | NFKC：① → 1 |
| `"…"` | `<s> ▁... </s>` | `[0, 153, 2]` | NFKC：… → ... |
| `"🙂 emoji"` | `<s> ▁🙂 ▁e moji </s>` | `[0, 3143, 28, 121505, 2]` | emoji 可成独立 piece |
| `"𠀀"`（U+20000） | `<s> ▁ <unk> </s>` | `[0, 6, 3, 2]` | 无 byte fallback，直接 unk |
| `"a<mask>b"` / `"a <mask> b"` | `<s> ▁a <mask> ▁b </s>` | `[0, 10, 250001, 876, 2]` | `<mask>` 的 AddedToken `lstrip=true`，两种输入结果相同 |
| `"<s> raw"` | `<s> <s> ▁raw </s>` | `[0, 0, 49649, 2]` | 原文中的 special 字符串会被识别为 special |
| `"don't"` | `<s> ▁don ' t </s>` | `[0, 2301, 25, 18, 2]` | 标点独立切分 |

补充：

- 特殊 token 匹配在 SP 分词之前；`<s>`、`</s>`、`<mask>`、`<unk>`、`<pad>` 出现在原始文本里都会被当作 special。
- `<mask>` 只在极少数场景使用；普通 embedding 输入不应包含它。
- 不会做小写化（`sentence_bert_config.json: do_lower_case=false`）。
- 空白归一与 `add_dummy_prefix` 共同保证：任何文本经 SP 后以 `▁` 开头（空串除外）。

## 5. 编码格式与长度边界

- 单句：`<s> + tokens + </s>`（`TemplateProcessing`，type_id 全 0）。
- 句对：`<s> A </s></s> B </s>`；BGE-M3 embedding 的官方用法是单句编码（FlagEmbedding 不支持句对输入），本规格只需实现单句。
- `model_max_length = 8192`（`tokenizer_config.json`），`max_seq_length = 8192`（`sentence_bert_config.json`）。
- 截断实测（9000 个 "hello "，fast tokenizer）：
  - `max_length=8192` → 长度 8192，首 3 个 `<s> ▁hell o`，末 3 个 `▁hell o </s>`；即保留 `<s>` 和最后的 `</s>`，总共最多 8190 个内容 token。
  - `max_length=8193` → 长度 8193；**tokenizer 不按 model_max_length 强制回落到 8192**。
  - `max_length=32768` → 长度 18002（不截断），仅打印 “longer than the specified maximum sequence length” 警告。
  - 结论：**8192 硬上限必须由运行时/CLI 强制执行**，不能依赖 tokenizer 的 model_max_length。
- `truncation_side='right'`：丢弃右侧内容，但保留末尾 `</s>`。中段/尾部内容被截断时最后一个内容 subword 可能是残缺词（如上面的 `▁hell` + `o`），这是 HF 既有行为，不是 bug。
- 右 padding：`pad_token_id=1`，`attention_mask=0`。

## 6. 与模型输入的关系

- HF `model_input_names = ["input_ids", "attention_mask"]`（v4.33 与 v5.12 源码一致）；批编码默认返回 keys 只有这两个。
- 显式 `return_token_type_ids=True` 时返回全 0 数组；模型 `type_vocab_size=1`，语义上不需要该输入。
- position_ids 不来自 tokenizer，而是模型根据 `input_ids != 1` 计算；精确公式与实测见 [bge-m3-architecture.md](bge-m3-architecture.md) §4。**tokenizer 契约只输出 input_ids + attention_mask，position_ids 由导出图/运行时按 mask 生成。**
- FlagEmbedding 推理路径：先逐条 `tokenizer(..., truncation=True, max_length=...)`（不 padding），排序后 `tokenizer.pad(padding=True, return_tensors='pt')`（右 padding，无 pad_to_multiple_of），再送入模型。见 `fe-m3.py` 与 `fe-tokenizer-compat.py` 快照。

## 7. HF slow / fast 与 Swift 实现建议

- FlagEmbedding 使用 `AutoTokenizer.from_pretrained`，默认 `use_fast=True`；BGE-M3 提供 `tokenizer.json`，所以**实际生效的是 fast tokenizer**。
- HF slow 路径（v4.33 `XLMRobertaTokenizer`）直接用 SentencePiece，并按 §3 的 +1 规则映射 id；本机验证 slow 规则的映射结果与 fast 的 250002 词表一致。
- Swift 侧可选路线：
  1. **移植 SentencePiece Unigram**：解析 `sentencepiece.bpe.model` 或 `tokenizer.json` 的 `[piece, score]`，实现 nmt_nfkc 归一化、Metaspace、Viterbi。难点在 `precompiled_charsmap` 是二进制编译表，Foundation 的 `precomposedStringWithCompatibilityMapping`（NFKC）只是近似，边界字符（全角标点、控制字符、组合字符）需要语料级对比。
  2. **包装/桥接 SentencePiece C++**（最稳）：直接得到与 HF slow/fast 一致的切分；仍需处理 special token 与 +1 映射之外的 HF fast 特有行为（原文 special 识别、`<mask>` lstrip、truncation 保留末端 `</s>`）。
  3. 无论哪条路线，必须用 [tokenizer-probe.json](../../research-evidence/bge-m3-2026-11-11/tokenizer-probe.json) 与本文件 §4 的样例做逐 id 对比，再补中英混排、emoji、罕见 CJK、控制字符、8192 边界的长文本语料。
- 验收建议：同一批文本分别用 HF fast、HF slow（v4.33）、Swift 输出 `input_ids`，要求逐 id 完全一致；不一致必须定位到归一化阶段或 special token 阶段。

## 8. 运行时契约（交给 coreai-export / runtime-cli）

1. 输入文本 → `input_ids: int32[1,L]`（含 `<s>`/`</s>`）、`attention_mask: int32[1,L]`；L ≤ 8192。
2. 固定 shape 执行时右 padding 到目标桶长度（如 256/512/1024/.../8192），pad id=1、mask=0；不要用 `pad_to_multiple_of` 之外的未定义行为。
3. 不要传 token_type_ids；如框架要求，填全 0。
4. position_ids 按 `cumsum(input_ids != 1) + 1`（首 token=2，pad=1）生成；不要用 `arange`。
5. 空文本是合法输入（`[0,2]`），dense 仍应返回 CLS 向量；sparse/colbert 需处理极短序列。
6. tokenizer 的 `model_max_length` 只是元数据；超过 8192 必须由 CLI 显式截断或拒绝。

## 9. 未验证项与风险

1. Foundation NFKC 与 `nmt_nfkc` precompiled charsmap 的逐字符等价性未验证（Swift 方案的主要风险）。
2. HF slow 路径未在本机实际执行（transformers 5.12 已统一为 fast-backed 类）；slow 规则依据 v4.33 源码与 SP 实测推导。
3. FlagEmbedding 的 `convert_id_to_token`（sparse 权重展示用，非模型输入）未纳入本契约。
4. 长文本 8192 边界的截断位置依赖 fast tokenizer 实现；若 Swift 自研 tokenizer 先截断再拼 special，需模拟 “special 也计入 max_length、末尾 `</s>` 保留” 的行为，否则 token 序列会与 HF 不同。
