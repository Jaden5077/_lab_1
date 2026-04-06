"""
Day 1 — LLM API Foundation
AICB-P1: AI Practical Competency Program, Phase 1

Instructions:
    1. Fill in every section marked with TODO.
    2. Do NOT change function signatures.
    3. Copy this file to solution/solution.py when done.
    4. Run: pytest tests/ -v
"""

import os
import time
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Estimated costs per 1K OUTPUT tokens (USD) — update if pricing changes
# ---------------------------------------------------------------------------
COST_PER_1K_OUTPUT_TOKENS = {
    "gpt-4o": 0.010,
    "gpt-4o-mini": 0.0006,
}

OPENAI_MODEL = "gpt-4o"
OPENAI_MINI_MODEL = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Task 1 — Call GPT-4o
# ---------------------------------------------------------------------------
def call_openai(
    prompt: str,
    model: str = OPENAI_MODEL,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
) -> tuple[str, float]:
    """
    Call the OpenAI Chat Completions API and return the response text + latency.

    Args:
        prompt:      The user message to send.
        model:       The OpenAI model to use (default: gpt-4o).
        temperature: Sampling temperature (0.0 – 2.0).
        top_p:       Nucleus sampling threshold.
        max_tokens:  Maximum number of tokens to generate.

    Returns:
        A tuple of (response_text: str, latency_seconds: float).

    Hint:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    """
    # TODO: import OpenAI, create client, call chat.completions.create,
    #       measure start/end time, return (response_text, latency)
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()
    
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    start_time = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    end_time = time.time()
    latency = end_time - start_time
    response_text = response.choices[0].message.content
    return response_text, latency

    raise NotImplementedError("Implement call_openai")


# ---------------------------------------------------------------------------
# Task 2 — Call GPT-4o-mini
# ---------------------------------------------------------------------------
def call_openai_mini(
    prompt: str,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
) -> tuple[str, float]:
    """
    Call the OpenAI Chat Completions API using gpt-4o-mini and return the
    response text + latency.

    Args:
        prompt:      The user message to send.
        temperature: Sampling temperature (0.0 – 2.0).
        top_p:       Nucleus sampling threshold.
        max_tokens:  Maximum number of tokens to generate.

    Returns:
        A tuple of (response_text: str, latency_seconds: float).

    Hint:
        Reuse call_openai() by passing model=OPENAI_MINI_MODEL.
    """
    # TODO: call call_openai with model=OPENAI_MINI_MODEL
    
    # raise NotImplementedError("Implement call_openai_mini")

    return call_openai(prompt=prompt, model=OPENAI_MINI_MODEL, temperature=temperature, top_p=top_p, max_tokens=max_tokens)


# ---------------------------------------------------------------------------
# Task 3 — Compare GPT-4o vs GPT-4o-mini
# ---------------------------------------------------------------------------
def compare_models(prompt: str) -> dict:
    """
    Call both gpt-4o and gpt-4o-mini with the same prompt and return a
    comparison dictionary.

    Args:
        prompt: The user message to send to both models.

    Returns:
        A dict with keys:
            - "gpt4o_response":      str
            - "mini_response":       str
            - "gpt4o_latency":       float
            - "mini_latency":        float
            - "gpt4o_cost_estimate": float  (estimated USD for the response)

    Hint:
        Cost estimate = (len(response.split()) / 0.75) / 1000 * COST_PER_1K_OUTPUT_TOKENS["gpt-4o"]
        (0.75 words ≈ 1 token is a rough approximation)
    """
    # TODO: call call_openai and call_openai_mini, assemble and return the dict
    gpt4o_response, gpt4o_latency = call_openai(prompt)
    mini_response, mini_latency = call_openai_mini(prompt)
    gpt4o_cost_estimate = (len(gpt4o_response.split()) / 0.75) / 1000 * COST_PER_1K_OUTPUT_TOKENS["gpt-4o"]
    return {
        "gpt4o_response": gpt4o_response,
        "mini_response": mini_response,
        "gpt4o_latency": gpt4o_latency,
        "mini_latency": mini_latency,
        "gpt4o_cost_estimate": gpt4o_cost_estimate,
    }

    # raise NotImplementedError("Implement compare_models")


# ---------------------------------------------------------------------------
# Task 4 — Streaming chatbot with conversation history
# ---------------------------------------------------------------------------
def streaming_chatbot() -> None:
    """
    Run an interactive streaming chatbot in the terminal.

    Behaviour:
        - Streams tokens from OpenAI as they arrive (print each chunk).
        - Maintains the last 3 conversation turns in history.
        - Typing 'quit' or 'exit' ends the loop.

    Hints:
        - Keep a list `history` of {"role": ..., "content": ...} dicts.
        - Use stream=True in client.chat.completions.create() and iterate:
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                print(delta, end="", flush=True)
        - After each turn, append the assistant reply to history.
        - Trim history to the last 3 turns: history = history[-3:]
    """
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv()

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    history = []

    print("Chatbot sẵn sàng! Gõ 'quit' hoặc 'exit' để thoát.\n")

    while True:
        user_input = input("Bạn: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Tạm biệt!")
            break

        # Thêm tin nhắn người dùng vào lịch sử
        history.append({"role": "user", "content": user_input})

        # Gọi API với stream=True
        stream = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=history,
            stream=True,
        )

        # In từng token khi nhận được
        print("Assistant: ", end="", flush=True)
        assistant_reply = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            print(delta, end="", flush=True)
            assistant_reply += delta
        print()  # xuống dòng sau khi xong

        # Thêm phản hồi của assistant vào lịch sử
        history.append({"role": "assistant", "content": assistant_reply})

        # Giữ 3 lượt gần nhất (mỗi lượt = 1 user + 1 assistant = 2 messages)
        history = history[-6:]


# ---------------------------------------------------------------------------
# Bonus Task A — Retry with exponential backoff
# ---------------------------------------------------------------------------
def retry_with_backoff(
    fn: Callable,
    max_retries: int = 3,
    base_delay: float = 0.1,
) -> Any:
    """
    Call fn(). If it raises an exception, retry up to max_retries times
    with exponential backoff (base_delay * 2^attempt).

    Args:
        fn:          Zero-argument callable to execute.
        max_retries: Maximum number of retry attempts.
        base_delay:  Initial delay in seconds before the first retry.

    Returns:
        The return value of fn() on success.

    Raises:
        The last exception raised by fn() after all retries are exhausted.
    """
    # TODO: implement retry loop with exponential backoff
    last_exception = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            last_exception = e
            if attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                time.sleep(delay)
    raise last_exception


# ---------------------------------------------------------------------------
# Bonus Task B — Batch compare
# ---------------------------------------------------------------------------
def batch_compare(prompts: list[str]) -> list[dict]:
    """
    Run compare_models on each prompt in the list.

    Args:
        prompts: List of prompt strings.

    Returns:
        List of dicts, each being the compare_models result with an extra
        key "prompt" containing the original prompt string.
    """
    # TODO: iterate over prompts, call compare_models, add "prompt" key
    batch_results = []
    for prompt in prompts:
        result = compare_models(prompt)
        result["prompt"] = prompt
        batch_results.append(result)
    return batch_results


# ---------------------------------------------------------------------------
# Bonus Task C — Format comparison table
# ---------------------------------------------------------------------------
def format_comparison_table(results: list[dict]) -> str:
    """
    Format a list of compare_models results as a readable text table.

    Args:
        results: List of dicts as returned by batch_compare.

    Returns:
        A formatted string table with columns:
        Prompt | GPT-4o Response | Mini Response | GPT-4o Latency | Mini Latency

    Hint:
        Truncate long text to 40 characters for readability.
    """
    # TODO: build and return a formatted table string
    if not results:
        return "No results to display."

    header = f"{'Prompt':<40} | {'GPT-4o Response':<40} | {'Mini Response':<40} | {'GPT-4o Latency':<15} | {'Mini Latency':<15}"
    separator = "-" * len(header)
    
    lines = [header, separator]
    
    for res in results:
        prompt = (res["prompt"][:37] + "...") if len(res["prompt"]) > 40 else res["prompt"]
        gpt4o_resp = (res["gpt4o_response"][:37] + "...") if len(res["gpt4o_response"]) > 40 else res["gpt4o_response"]
        mini_resp = (res["mini_response"][:37] + "...") if len(res["mini_response"]) > 40 else res["mini_response"]
        
        line = f"{prompt:<40} | {gpt4o_resp:<40} | {mini_resp:<40} | {res['gpt4o_latency']:<15.4f} | {res['mini_latency']:<15.4f}"
        lines.append(line)
        
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point for manual testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_prompt = "Hãy kể cho tôi một sự thật thú vị về Việt Nam."
    # print("=== Comparing models ===")
    # result = compare_models(test_prompt)
    # for key, value in result.items():
    #     print(f"{key}: {value}")

    # print("\n=== Starting chatbot (type 'quit' to exit) ===")
    # streaming_chatbot()

    # res = call_openai(prompt=test_prompt, temperature=1.0)
    # print(res)
    # res2 = call_openai_mini(prompt=test_prompt)
    # print(res2)
    # res3 = compare_models(test_prompt)
    # print(res3)

    # --- Bonus Task A: Retry with Backoff ---
    print("\n=== Testing Bonus Task A: Retry with Backoff ===")
    call_count = 0
    def flaky_function():
        global call_count
        call_count += 1
        if call_count < 3:
            print(f"  Attempt {call_count}: Failing...")
            raise ValueError("Temporary error")
        print(f"  Attempt {call_count}: Success!")
        return "Final Result"

    try:
        res = retry_with_backoff(flaky_function, max_retries=3, base_delay=0.2)
        print(f"Retry result: {res}")
    except Exception as e:
        print(f"Retry failed: {e}")

    # --- Bonus Task B & C: Batch Compare & Table ---
    print("\n=== Testing Bonus Task B & C: Batch Compare & Table ===")
    test_prompts = [
        "What is the capital of France?",
        "Write a 2-line poem about coding.",
        "How many planets are in the solar system?"
    ]
    
    # Batch compare (Note: This will call the real OpenAI API if keys are set)
    # results = batch_compare(test_prompts)
    # table = format_comparison_table(results)
    # print(table)

    # Manual mock for table testing to avoid API costs during local test run
    mock_results = [
        {
            "prompt": "What is the capital of France?",
            "gpt4o_response": "The capital of France is Paris.",
            "mini_response": "Paris.",
            "gpt4o_latency": 0.85,
            "mini_latency": 0.42,
            "gpt4o_cost_estimate": 0.0001
        },
        {
            "prompt": "Write a 2-line poem about coding.",
            "gpt4o_response": "Logic flows in lines of light,\nSolving problems through the night.",
            "mini_response": "Code is art in every line,\nMakes the world work just fine.",
            "gpt4o_latency": 1.2,
            "mini_latency": 0.6,
            "gpt4o_cost_estimate": 0.0002
        }
    ]
    print("Formatted Table (Mocked Data):")
    print(format_comparison_table(mock_results))

