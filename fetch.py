from pathlib import Path
import subprocess, json, hashlib, concurrent.futures


def get(url):
    return subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])


def fetch(row):
    p = Path("data") / row["name"]
    data = p.read_bytes() if p.exists() else get(row["download_url"])
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == row["sha"], p
    p.write_bytes(data)


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                fetch,
                json.loads(
                    get(
                        "https://api.github.com/repos/aavail/ai-workflow-capstone/contents/cs-train"
                    )
                ),
            )
        )
