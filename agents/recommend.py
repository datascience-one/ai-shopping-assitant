#
# # SPDX-License-Identifier: Apache-2.0
# # Copyright (c) 2026 Data Science Academy Pvt. Ltd. (https://www.datascience.one)
# ##

"""
agents/recommend.py
-------------------
Recommend Agent — sends top products to an LLM and gets a natural language recommendation.
"""

import config


def build_prompt(user_query: str, top_products: list[dict]) -> str:
    """Builds the prompt to send to the LLM."""
    product_lines = []
    for i, p in enumerate(top_products, start=1):
        product_lines.append(
            f"{i}. {p['product_name']} by {p['brand']}\n"
            f"   Store: {p['store']} | Price: Rs {p['price']} (MRP: Rs {p['mrp']})\n"
            f"   Rating: {p['rating']}/5 ({p['review_count']} reviews)\n"
            f"   Specs: {p['key_specs']}\n"
            f"   Pros: {p['pros']}\n"
            f"   Cons: {p['cons']}\n"
            f"   Score: {p.get('score', 'N/A')}/100"
        )

    products_text = "\n\n".join(product_lines)

    prompt = f"""You are a helpful shopping assistant. A user is looking for: "{user_query}"

Based on the available products, here are the top recommendations:

{products_text}

Please give a friendly, concise recommendation in 3–5 sentences.
- Mention which product offers the best value and why.
- Point out any trade-offs the user should know about.
- Suggest which store to buy from based on the price.
- Do not make up any information not provided above.
"""
    return prompt


def _build_fallback_response(provider: str, top_products: list[dict]) -> str:
    """Placeholder response when the LLM provider is not implemented yet."""
    product_summary = "\n".join(
        f"  {i + 1}. {p['product_name']} ({p['store']}) "
        f"— Rs {p['price']} — score {p.get('score', 'N/A')}"
        for i, p in enumerate(top_products)
    )
    return (
        f"[LLM not yet connected — implement _call_{provider}() in agents/recommend.py]\n\n"
        f"Pipeline is working correctly. Top {len(top_products)} results found:\n"
        f"{product_summary}"
    )


def get_recommendation(user_query: str, top_products: list[dict]) -> str:
    """
    Sends the top products to the configured LLM and returns a recommendation.

    - Provider not implemented yet -> placeholder message
    - LLM call fails (bad key, wrong model, quota) -> readable "[LLM error: ...]" message
    """
    if not top_products:
        return "Sorry, I could not find any products matching your request. Try a different search."

    prompt = build_prompt(user_query, top_products)
    provider = config.LLM_PROVIDER.lower()

    if provider not in ("gemini", "openai", "anthropic"):
        raise ValueError(
            f"Unknown LLM_PROVIDER: '{provider}'. Set it to gemini, openai, or anthropic in .env"
        )

    try:
        if provider == "gemini":
            return _call_gemini(prompt)
        elif provider == "openai":
            return _call_openai(prompt)
        else:
            return _call_anthropic(prompt)
    except NotImplementedError:
        return _build_fallback_response(provider, top_products)
    except Exception as e:
        return f"[LLM error: {type(e).__name__}: {e}]"


# ─────────────────────────────────────────────────────────────────────────────
# LLM Provider Implementations
# ─────────────────────────────────────────────────────────────────────────────

def _call_gemini(prompt: str) -> str:
    """
    Calls the Google Gemini API and returns the response text.

    The model name comes from GEMINI_MODEL in .env (through config.py).
    """
    from google import genai

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
    )
    text = response.text
    if not text:
        raise RuntimeError("Gemini returned an empty response")
    return text


def _call_openai(prompt: str) -> str:
    """Calls the OpenAI API (not implemented yet)."""
    raise NotImplementedError("OpenAI integration not yet implemented. See TODO in _call_openai()")


def _call_anthropic(prompt: str) -> str:
    """Calls the Anthropic Claude API (not implemented yet)."""
    raise NotImplementedError("Anthropic integration not yet implemented. See TODO in _call_anthropic()")
