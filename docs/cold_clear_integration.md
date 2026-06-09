# Cold Clear Integration

Headtris uses a Python `ctypes` adapter to call the Cold Clear C API from Flask.

## Files

```text
backend/cold_clear/cold_clear_adapter.py
backend/cold_clear/cold_clear.dll
```

Generated debug logs are written to:

```text
logs/cold_clear_debug.log
```

`logs/` is ignored by git.

## Health Check

Run the server:

```bat
python app.py
```

Open:

```text
http://127.0.0.1:5000/api/health
```

Expected when Cold Clear is available:

```json
{
  "ai_ready": true,
  "cold_clear": {
    "available": true
  }
}
```

## Rebuilding Cold Clear

If the DLL is missing, install Rust and build the c-api package:

```bat
cd cold-clear-master
cargo build --release -p c-api
cd ..
```

Then copy the generated DLL to:

```text
backend/cold_clear/cold_clear.dll
```

## Request Flow

```text
Browser JS BotController
POST /api/ai/decide
Flask app.py
backend/cold_clear/cold_clear_adapter.py
cold_clear.dll
expectedCells response
Headtris forcePlacement()
```
