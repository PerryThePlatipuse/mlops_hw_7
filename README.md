# Замеры Qwen на Mac

[Отчёт](REPORT.md) · [Таблицы](RESULTS.md) · [Сырые замеры](measurements.json)

## Как повторить

На Mac с Apple Silicon нужен Python 3.9+ и архив `llama-b10976-bin-macos-arm64.tar.gz` рядом со скриптом. [Релиз llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b10976)

```bash
tar -xzf llama-b10976-bin-macos-arm64.tar.gz

weights=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/6dd44a1
for quant in q4_k_m q8_0; do
  file="qwen2.5-0.5b-instruct-${quant}.gguf"
  curl -fL -C - -o "$file" "$weights/$file"
done

curl -fL -o tiny-shakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt

python3 benchmark.py run --server llama-b10976/llama-server \
  --q4 qwen2.5-0.5b-instruct-q4_k_m.gguf --q8 qwen2.5-0.5b-instruct-q8_0.gguf \
  --dataset tiny-shakespeare.txt --out rerun --repeats 5
```

Скрипт пишет таблицу, JSON и логи в новую папку `rerun`. Команда ниже собирает таблицу из существующего JSON без инференса.

```bash
python3 benchmark.py summarize measurements.json
```
