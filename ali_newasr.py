"""ASR 字级对齐 - 使用 FunASR Paraformer-Large 模型（ali_newasr = a1 算法 + paraformer-large）"""
from funasr import AutoModel
import os

try:
    from pypinyin import lazy_pinyin, Style
except ImportError:
    lazy_pinyin = None
    Style = None


# 标点符号集合（用于过滤与还原）
# 标点差异不计入准确率：仅比较发音/字面，忽略标点
PUNCT = set("。，、；：！？""''（）【】《》…—～·,.!?;:'\"()[]")

# 提前创建输出目录，避免权限问题
os.makedirs("./asr_alignment", exist_ok=True)

# 初始化 FunASR Paraformer-Large 模型（带时间戳 + 标点恢复，适配中文 TTS 对齐）
model = AutoModel(
    model="iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    model_revision="v2.0.4",
    punc_model="ct-punc",  # 标点恢复：为识别结果添加。，、；：！？等标点
    cache_dir="/root/.cache/modelscope",
    disable_update=True,
    disable_pbar=True,
)

def _normalize_for_compare(text):
    """去掉标点和空格，用于准确率对比。标点不一致不算错误，只比较字面发音。"""
    return "".join(c for c in text if c not in PUNCT and c != " ")


def _to_pinyin_seq(text):
    """将文本转为拼音序列（逐字），同音字视为相同。非中文原样保留。"""
    if not text:
        return []
    if lazy_pinyin is None:
        return list(text)  # 无 pypinyin 时退化为字面比较
    out = []
    for c in text:
        if '\u4e00' <= c <= '\u9fff':
            py = lazy_pinyin(c, style=Style.NORMAL, errors="ignore")
            out.append((py[0] if py else c).lower())
        else:
            out.append(c)
    return out


def _edit_distance(s1, s2):
    """Levenshtein 编辑距离"""
    if len(s1) < len(s2):
        return _edit_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j] + (c1 != c2), prev[j + 1] + 1, curr[j] + 1))
        prev = curr
    return prev[-1]


def _align_by_pinyin(ref_chars, asr_chars):
    """按拼音对齐 ref 与 asr，返回 ref[i] -> asr[j] 的映射（ref_idx -> asr_idx，-1 表示无对应）"""
    ref_py = _to_pinyin_seq("".join(ref_chars))
    asr_py = _to_pinyin_seq("".join(asr_chars))
    n_ref, n_asr = len(ref_py), len(asr_py)
    if n_asr == 0:
        return [-1] * n_ref

    # dp[i][j] = min edit distance for ref[:i], asr[:j]
    dp = [[0] * (n_asr + 1) for _ in range(n_ref + 1)]
    for i in range(n_ref + 1):
        dp[i][0] = i
    for j in range(n_asr + 1):
        dp[0][j] = j
    for i in range(1, n_ref + 1):
        for j in range(1, n_asr + 1):
            cost = 0 if ref_py[i - 1] == asr_py[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    # 回溯得到对齐：ref[i] -> asr[j]
    ref_to_asr = [-1] * n_ref
    i, j = n_ref, n_asr
    while i > 0 or j > 0:
        cost = 0 if (i > 0 and j > 0 and ref_py[i - 1] == asr_py[j - 1]) else 1
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + cost:
            ref_to_asr[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1  # ref 多一字，无 asr 对应
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            j -= 1  # asr 多一字，跳过
        else:
            break
    return ref_to_asr


def _find_longest_matching_segment(ref_py, asr_py):
    """找 ref_py[x:x+n] 与 asr_py[y:y+n] 拼音完全一致的最长连续段。返回 (best_len, best_x, best_y)。"""
    best_len, best_x, best_y = 0, 0, 0
    for x in range(len(ref_py)):
        for y in range(len(asr_py)):
            n = 0
            while (x + n < len(ref_py) and y + n < len(asr_py)
                   and ref_py[x + n] == asr_py[y + n]):
                n += 1
            if n > best_len:
                best_len, best_x, best_y = n, x, y
    return best_len, best_x, best_y


def _compute_aligned_pinyin_acc(ref_text, asr_chars, asr_ts_list):
    """统一函数：计算正确性 + 输出时间戳（用 ref 的字符，只保留正确部分）。
    规则1：ref 与 asr 除标点外长度一致 → 输出所有字符的时间戳和原音频（用均匀分布补足缺失时间戳）。
    规则2：长度不一致但中间有相同拼音段 ref[x:x+n]==asr[y:y+n] → 只返回该段的时间戳和对应音频。
    规则3：拼音完全不同 → 才返回空时间戳和空音频。
    返回 (acc, n_ref, err, timestamp_list)。timestamp_list 为 [(char, start, end), ...]。"""
    ref_content = [c for c in ref_text if c not in PUNCT and c != " "]
    asr_chars_clean = [c for c in asr_chars if c not in PUNCT and c != " "]
    # asr_clean_to_full: asr_chars_clean 下标 -> asr_chars 下标（用于取 asr_ts_list）
    asr_clean_to_full = [i for i, c in enumerate(asr_chars) if c not in PUNCT and c != " "]

    if asr_ts_list:
        total_start = asr_ts_list[0][0] / 1000
        total_end = asr_ts_list[-1][1] / 1000
        total_dur = total_end - total_start
    else:
        total_start, total_end, total_dur = 0.0, 0.1, 0.1

    out = []
    n_ref = len(ref_content)
    n_asr_clean = len(asr_chars_clean)
    n_ts = len(asr_ts_list)

    if n_ref == 0:
        return 100.0, 0, 0, []

    ref_py = _to_pinyin_seq("".join(ref_content))
    asr_py = _to_pinyin_seq("".join(asr_chars_clean))
    err = _edit_distance(ref_py, asr_py)
    acc = max(0, (len(ref_py) - err) / len(ref_py) * 100) if ref_py else 0.0

    def _ts_for_asr_clean_idx(k):
        """asr_chars_clean 下标 k 对应的时间戳（秒）。"""
        if k < len(asr_clean_to_full):
            idx = asr_clean_to_full[k]
            if idx < n_ts:
                return asr_ts_list[idx][0] / 1000, asr_ts_list[idx][1] / 1000
        return None

    def _insert_punct(out_chars, total_start):
        result = []
        out_idx = 0
        for c in ref_text:
            if c in PUNCT or c == " ":
                if result:
                    result.append((c, result[-1][2], result[-1][2]))
                elif out_chars:
                    result.append((c, total_start, total_start))
            else:
                if out_idx < len(out_chars):
                    result.append(out_chars[out_idx])
                    out_idx += 1
        return result

    # 规则1：长度一致 → 输出所有字符的时间戳（原音频，不截断）
    if n_ref == n_asr_clean:
        for i, c in enumerate(ref_content):
            ts = _ts_for_asr_clean_idx(i)
            if ts:
                s, e = ts
                out.append((c, s, e))
            else:
                dur_per = total_dur / n_ref if n_ref else 0.1
                s = total_start + i * dur_per
                e = total_start + (i + 1) * dur_per
                out.append((c, s, e))
        return 100.0, len(ref_py), 0, _insert_punct(out, total_start)

    # 规则2：长度不一致 → 找最长连续拼音匹配段
    best_len, best_x, best_y = _find_longest_matching_segment(ref_py, asr_py)

    # 规则3：拼音完全不同 → 返回空
    if best_len == 0:
        return acc, len(ref_py), err, []

    # 有匹配段：只输出 ref_content[best_x:best_x+best_len] 的时间戳（用 asr 对应段）
    for i in range(best_len):
        c = ref_content[best_x + i]
        ts = _ts_for_asr_clean_idx(best_y + i)
        if ts:
            s, e = ts
            out.append((c, s, e))
        else:
            dur_per = total_dur / best_len if best_len else 0.1
            s = total_start + i * dur_per
            e = total_start + (i + 1) * dur_per
            out.append((c, s, e))

    # 仅返回匹配段，不插入整句标点（匹配段是 ref 的子串，下游会按此截取音频）
    return 100.0, best_len, 0, out


def calc_accuracy(ref_text, asr_text):
    """兼容接口：仅计算准确率。内部调用 _compute_aligned_pinyin_acc。"""
    asr_chars = list(_normalize_for_compare(asr_text))
    acc, n_ref, err, _ = _compute_aligned_pinyin_acc(ref_text, asr_chars, [])
    return acc, n_ref, err


def _merge_ref_with_timestamps(ref_text, asr_chars, asr_ts_list):
    """兼容接口：仅输出时间戳。内部调用 _compute_aligned_pinyin_acc。"""
    _, _, _, ts_list = _compute_aligned_pinyin_acc(ref_text, asr_chars, asr_ts_list)
    return ts_list


# 单条音频对齐函数（适配你的 TTS 数据路径）
def asr_align(audio_path, ref_text=None):
    try:
        # FunASR generate 返回 [{"key", "text", "timestamp"}, ...]
        results = model.generate(input=audio_path, batch_size_s=300)

        if not results:
            print(f"❌ 失败：{audio_path}，无识别结果")
            return None, None

        result = results[0]
        text = result.get("text", "")
        timestamp = result.get("timestamp", [])

        # 若有参考文本，统一计算正确性+时间戳（含标点）
        if ref_text:
            chars = list(text.replace(" ", ""))
            acc, n_ref, err, merged = _compute_aligned_pinyin_acc(ref_text, chars, timestamp or [])
            alignment = [f"{c}\t{s:.3f}\t{e:.3f}" for c, s, e in merged]
        else:
            # 纯 ASR，无标点
            alignment = []
            chars = list(text.replace(" ", ""))
            ts_list = timestamp or []
            if ts_list and len(chars) == len(ts_list):
                for char, ts in zip(chars, ts_list):
                    start, end = ts[0] / 1000, ts[1] / 1000
                    alignment.append(f"{char}\t{start:.3f}\t{end:.3f}")
            elif ts_list:
                total_dur = (ts_list[-1][1] - ts_list[0][0]) / 1000 if len(ts_list) > 1 else 0.1
                dur_per = total_dur / len(chars) if chars else 0
                for i, char in enumerate(chars):
                    alignment.append(f"{char}\t{i * dur_per:.3f}\t{(i + 1) * dur_per:.3f}")
            elif chars:
                dur = 0.1 / len(chars)
                for i, char in enumerate(chars):
                    alignment.append(f"{char}\t{i * dur:.3f}\t{(i + 1) * dur:.3f}")
            acc, n_ref, err = None, 0, 0

        # 保存对齐结果（与音频同名的 txt 文件）
        audio_name = os.path.basename(audio_path).replace(".wav", ".txt")
        save_path = os.path.join("./asr_alignment", audio_name)
        with open(save_path, "w", encoding="utf-8") as f:
            f.write("\n".join(alignment))

        acc_str = f" 准确率 {acc:.1f}%" if acc is not None else ""
        print(f"✅ 成功：{audio_path} → {save_path}{acc_str}")
        acc_info = (acc, n_ref, err) if ref_text else None
        return alignment, acc_info

    except Exception as e:
        print(f"❌ 失败：{audio_path}，错误：{str(e)}")
        import traceback
        traceback.print_exc()
        return None, None


# 从 meta_train_vits.txt 读取并批量处理
def load_meta(meta_path, limit=100):
    """读取 meta 文件，返回 [(segment_id, gender, text), ...]"""
    items = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            parts = line.split("|", 2)  # segment_xxx|female|text
            if len(parts) >= 3:
                items.append((parts[0], parts[1], parts[2]))
    return items


# 调用示例：读取 100 条 meta_train_vits.txt 进行处理
if __name__ == "__main__":
    root="/root/autodl-tmp/zlynew/womenvoice/lasttraincodebuddy"
    meta_path = root + "/segments/meta_train_vits.txt"
    segments_dir = root + "/segments"
    limit = 15000

    items = load_meta(meta_path, limit=limit)
    print(f"共加载 {len(items)} 条，开始 ASR 对齐（Paraformer-Large，使用 meta 参考文本含标点）...")

    success = 0
    acc_sum = 0.0
    total_ref_chars = 0
    total_errors = 0

    for i, (seg_id, gender, ref_text) in enumerate(items):
        audio_path = os.path.join(segments_dir, f"{seg_id}.wav")
        if not os.path.exists(audio_path):
            print(f"⚠️ 跳过 [{i+1}/{len(items)}] 音频不存在：{audio_path}")
            continue
        result = asr_align(audio_path, ref_text=ref_text)
        if result is not None:
            alignment, acc_info = result
            success += 1
            if acc_info:
                acc, n_ref, err = acc_info
                acc_sum += acc * n_ref
                total_ref_chars += n_ref
                total_errors += err

    print(f"\n完成：成功 {success}/{len(items)} 条")
    if total_ref_chars > 0:
        avg_acc = acc_sum / total_ref_chars
        print(f"ASR 字级准确率：{avg_acc:.1f}% （参考 {total_ref_chars} 字，共 {total_errors} 处错误）")
