# Ngrok Temporary Demo

This is for temporary Headtris demos only. It is not a production deployment.

## Start Headtris

Open a terminal in the project root and run:

```bat
scripts\start_headtris.bat
```

This starts the local Flask app with:

```bat
.\.venv\Scripts\python.exe app.py
```

It does not use Python from `PATH`, and it does not install packages.

Keep this window open.

## Start Ngrok

Open a second terminal in the project root and run:

```bat
scripts\start_ngrok.bat
```

This runs:

```bat
ngrok http 5000
```

Copy the generated `https://...ngrok...` URL and send it to your friend.

## Important Notes

- Your computer must stay on.
- Both the Headtris server window and ngrok window must stay open.
- Do not share the URL for too long.
- The ngrok URL may be different every time you start it.
- Anyone with the URL can reach your local Headtris server while ngrok is open.
- Policy V3 inference still runs on your local machine and uses your local GPU.
- Closing ngrok immediately stops the public demo URL.

## Stop The Demo

Close the ngrok window first, then close the Headtris server window.
