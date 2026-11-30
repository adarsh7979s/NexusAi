"""Quick SSE streaming test."""
import httpx

def main():
    print("=== POST /chat/stream - SSE test ===")
    body = {"message": "Count from 1 to 5, one per line."}
    tokens = []
    with httpx.stream("POST", "http://127.0.0.1:8000/chat/stream", json=body, timeout=120) as r:
        print(f"Status: {r.status_code}")
        ct = r.headers.get("content-type", "unknown")
        print(f"Content-Type: {ct}")
        for line in r.iter_lines():
            if line.startswith("data: "):
                data = line[6:]
                if data == "[DONE]":
                    print("\n--- Stream completed [DONE] ---")
                    break
                tokens.append(data)
                print(data, end="", flush=True)

    print(f"\nTotal tokens received: {len(tokens)}")

if __name__ == "__main__":
    main()
