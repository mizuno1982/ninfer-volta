import zlib, struct, json, os

D = "/data/muse-trial"
os.makedirs(D, exist_ok=True)

# ---- 可验证答案的合成图：四象限 红/绿/蓝/黄 ----
W, H = 320, 240
rows = []
for y in range(H):
    row = bytearray([0])
    for x in range(W):
        if x < W // 2 and y < H // 2:
            c = (215, 35, 35)
        elif x >= W // 2 and y < H // 2:
            c = (35, 175, 65)
        elif x < W // 2:
            c = (45, 75, 215)
        else:
            c = (235, 210, 45)
        row += bytes(c)
    rows.append(bytes(row))


def chunk(t, d):
    c = t + d
    return struct.pack(">I", len(d)) + c + struct.pack(">I", zlib.crc32(c) & 0xffffffff)


png = b"\x89PNG\r\n\x1a\n"
png += chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
png += chunk(b"IDAT", zlib.compress(b"".join(rows), 9))
png += chunk(b"IEND", b"")
open(os.path.join(D, "test-image.png"), "wb").write(png)

PARA = (
    "The archive stores observations as records with a timestamp, a device identifier and a "
    "measurement window. Records are appended on arrival, and a background worker later verifies "
    "checksums and rewrites closed windows into hourly blocks, with a few retries for verification "
    "failures. Operators query the blocks sequentially through an interface that paginates by "
    "window start, and the same interface can replay a window for auditing. Retention is enforced "
    "by a sweeper that deletes blocks older than the configured horizon, and each deletion is "
    "journaled so that an operator can prove what was removed and when. "
)


def words(n):
    out = []
    total = 0
    while total < n:
        out.append(PARA)
        total += len(PARA.split())
    return " ".join(" ".join(out).split()[:n])


def mk(path, nwords, prompt):
    text = words(nwords)
    msgs = [{"role": "user", "content": text + "\n\n" + prompt}]
    json.dump({"messages": msgs}, open(os.path.join(D, path), "w"))
    return len(text.split())


def mkchat(path, turns):
    json.dump({"messages": turns}, open(os.path.join(D, path), "w"))


print("words prompt-4k :", mk("prompt-4k.json", 2900, "Summarize the passage above in three sentences."))
print("words prompt-12k:", mk("prompt-12k.json", 8800, "Summarize the passage above in three sentences."))
print("words prompt-28k:", mk("prompt-28k.json", 20500, "Summarize the passage above in three sentences."))
print("words prompt-14k:", mk("prompt-14k.json", 10200, "Summarize the passage above in three sentences."))

M = "Muse-Glimmer-1.5-30B-Uncensored"
mkchat("req-cap.json", [{"role": "user", "content": "What is the capital of France? Reply with only the city name."}])
mkchat("req-zh.json", [{"role": "user", "content": "用一句话说明什么是向量数据库。"}])
mkchat("req-strict.json", [{"role": "user", "content": "Reply with exactly the word: banana"}])
mkchat("req-math.json", [{"role": "user", "content": "What is 17 * 23? Reply with only the number."}])
mkchat("req-date.json", [{"role": "user", "content": "What is today's date? Answer with only the date in YYYY-MM-DD format."}])
mkchat(
    "req-multi.json",
    [
        {"role": "user", "content": "My name is Ada and I work on storage systems."},
        {"role": "assistant", "content": "Nice to meet you, Ada."},
        {"role": "user", "content": "What is my name and what do I work on? Answer in one sentence."},
    ],
)
mkchat("req-count.json", [{"role": "user", "content": "Count from 1 to 20, comma separated, then say DONE."}])
mkchat("req-reason.json", [{"role": "user", "content": "Is 1729 an interesting number? Explain briefly."}])
json.dump({"prompt": "Write one sentence about the sea."}, open(os.path.join(D, "req-completion.json"), "w"))
json.dump(
    {"model": M, "messages": [{"role": "user", "content": "What is the capital of France? Reply with only the city name."}], "max_tokens": 5, "temperature": 0},
    open(os.path.join(D, "req-max5.json"), "w"),
)
json.dump(
    {"model": M, "messages": [{"role": "user", "content": "What is the capital of France? Reply with only the city name."}], "stream": True, "max_tokens": 200, "temperature": 0},
    open(os.path.join(D, "req-stream.json"), "w"),
)
json.dump({"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}, open(os.path.join(D, "req-badmodel.json"), "w"))
json.dump({"model": M, "messages": [], "max_tokens": 16}, open(os.path.join(D, "req-empty.json"), "w"))
for eff in ("none", "low", "high"):
    json.dump(
        {"model": M, "messages": [{"role": "user", "content": "Is 1729 an interesting number? Explain briefly."}], "reasoning_effort": eff, "max_tokens": 600, "temperature": 0},
        open(os.path.join(D, "req-eff-%s.json" % eff), "w"),
    )

print("requests written:", len([f for f in os.listdir(D) if f.startswith("req-")]))
print("image bytes:", os.path.getsize(os.path.join(D, "test-image.png")))
