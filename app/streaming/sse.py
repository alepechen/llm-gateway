import json
from typing import AsyncIterator, Any

async def sse_encode(source: AsyncIterator[dict[str, Any]]) -> AsyncIterator[str]:
    """Protocol layer: Formats clean python dictionaries into an SSE stream."""
    async for payload in source:
        yield f"data: {json.dumps(payload)}\n\n"
    
    # If the generator finishes gracefully without error, append the closing SSE token
    yield "data: [DONE]\n\n"