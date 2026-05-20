from app import app


def check(client, method, path, expected=200, **kwargs):
    response = getattr(client, method)(path, **kwargs)
    if response.status_code != expected:
        raise AssertionError(f"{method.upper()} {path} returned {response.status_code}")
    return response


def main():
    client = app.test_client()

    check(client, "get", "/")
    check(client, "get", "/status")
    check(client, "get", "/items")
    check(client, "get", "/stats")
    check(client, "get", "/hnsw-info")
    check(client, "get", "/doc/list")

    vector = ",".join(["0.9", "0.8", "0.7", "0.6"] + ["0.1"] * 12)
    check(client, "get", f"/search?v={vector}&k=3&metric=cosine&algo=hnsw")
    check(client, "get", f"/benchmark?v={vector}&k=3&metric=cosine")

    print("Smoke tests passed.")


if __name__ == "__main__":
    main()
