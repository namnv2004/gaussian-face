import httpx
from fastapi import Request, Response
from fastapi.responses import HTMLResponse

async def proxy_viser(request: Request, path: str = ""):
    """Proxy requests to Viser server on port 9002"""
    viser_url = f"http://127.0.0.1:9002/{path}"
    
    async with httpx.AsyncClient() as client:
        try:
            # Forward the request
            response = await client.request(
                method=request.method,
                url=viser_url,
                headers={key: value for key, value in request.headers.items() if key.lower() not in ["host", "content-length"]},
                content=await request.body() if request.method in ["POST", "PUT", "PATCH"] else None,
                params=request.query_params,
                timeout=10.0
            )
            
            # Build headers that allow iframe embedding, removing problematic ones
            new_headers = {}
            for key, value in response.headers.items():
                key_lower = key.lower()
                # Skip headers that cause issues
                if key_lower not in ["x-frame-options", "content-security-policy", "content-length", "transfer-encoding", "content-encoding"]:
                    new_headers[key] = value
            new_headers["Access-Control-Allow-Origin"] = "*"
            
            return Response(
                content=response.content,
                status_code=response.status_code,
                headers=new_headers,
                media_type=response.headers.get("content-type", "text/html")
            )
        except httpx.ConnectError:
            return HTMLResponse(
                content="""
                <html>
                <head><style>
                    body { background: #1a1a2e; color: #666; font-family: sans-serif; 
                           display: flex; align-items: center; justify-content: center; 
                           height: 100vh; margin: 0; flex-direction: column; }
                    .spinner { width: 50px; height: 50px; border: 4px solid #333; 
                               border-top: 4px solid #6366f1; border-radius: 50%; 
                               animation: spin 1s linear infinite; margin-bottom: 20px; }
                    @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
                </style></head>
                <body>
                    <div class="spinner"></div>
                    <p>Waiting for training to start...</p>
                    <p style="font-size: 12px; color: #444;">Viser server will be available during Phase 1</p>
                    <script>setTimeout(() => location.reload(), 3000);</script>
                </body>
                </html>
                """,
                status_code=200
            )
