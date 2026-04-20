import os
from urllib.parse import urlparse

from agents.orchestrator_agent import orchestrator_agent
from config import validate_config


def _is_valid_url(url):
    parsed = urlparse((url or "").strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _get_source():
    source_type = input("Enter source type (pdf/url): ").strip().lower()

    if source_type == "pdf":
        source_value = input("Enter PDF path (e.g., data/sample.pdf): ").strip()
        if not os.path.exists(source_value):
            print(f"Invalid PDF path: '{source_value}' does not exist.")
            raise SystemExit(1)
        return source_type, source_value

    if source_type == "url":
        source_value = input("Enter URL: ").strip()
        if not _is_valid_url(source_value):
            print("Invalid URL. Please provide a full URL starting with http:// or https://")
            raise SystemExit(1)
        return source_type, source_value

    print("Invalid source type. Choose one of: pdf, url")
    raise SystemExit(1)


def main():
    try:
        validate_config()
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        raise SystemExit(1)

    source_type, source_value = _get_source()

    while True:
        query = input("\nAsk question (type 'exit' to quit): ").strip()

        if query.lower() == "exit":
            print("Goodbye")
            break

        if not query:
            print("Please enter a question.")
            continue

        result = orchestrator_agent(query, source_type, source_value)

        if "error" in result:
            print("\nError:", result["error"])
            continue

        print("\nSummary:")
        print(result["summary"])

        print("\nAnswer:")
        print(result["answer"])

        print("\nVerification:", result["status"])
        print("Confidence:", result["confidence"])

        verification_text = result.get("verification")
        if verification_text:
            print("\nVerification Details:")
            print(verification_text)

        metrics = result.get("metrics", {})
        if metrics:
            print(
                "\nMetrics:",
                f"retrieval={metrics.get('retrieval_ms', 0)}ms,",
                f"summary={metrics.get('summary_ms', 0)}ms,",
                f"generation={metrics.get('generation_ms', 0)}ms,",
                f"verification={metrics.get('verification_ms', 0)}ms,",
                f"total={metrics.get('total_ms', 0)}ms,",
                f"chunks={metrics.get('retrieved_chunks', 0)},",
                f"retries={metrics.get('retries', 0)}",
            )


if __name__ == "__main__":
    main()
