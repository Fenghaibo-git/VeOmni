# VeOmni documents

## Model guides

- [Qwen3 Router: Docker, modeling, loss, and checkpoints](examples/qwen3_router.md)
- [Qwen3 Router attention semantics and `de22fa0c` boundary tests](examples/qwen3_router_attention_semantics.md)

## Build the docs

```bash
# Install dependencies.
pip install -r requirements-docs.txt

# Build the docs.
make clean
make html
```

## Open the docs with your browser

```bash
python -m http.server -d _build/html/
```
Launch your browser and open localhost:8000.
