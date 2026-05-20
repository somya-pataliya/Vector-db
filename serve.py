from app import app


if __name__ == "__main__":
    print("================================")
    print("VectorDB Python Running")
    print("http://localhost:8080")
    print("================================")
    app.run(host="127.0.0.1", port=8080, debug=False, use_reloader=False)
