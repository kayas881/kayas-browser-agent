"""
Smoke test — verifies the core pipeline works end-to-end.

Launches a browser, navigates to example.com, extracts DOM elements,
and validates the perception layer produces correct PageState.
"""

import asyncio
import sys
import os

# Fix Windows console encoding
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, ".")

from src.config import settings
from src.execution.browser import BrowserManager
from src.perception.manager import PerceptionManager


async def smoke_test():
    """Quick smoke test of browser + perception."""
    print("=" * 60)
    print("SMOKE TEST: Browser + Perception Pipeline")
    print("=" * 60)

    browser = BrowserManager()
    perception = PerceptionManager()

    try:
        # 1. Launch browser
        print("\n[1/4] Launching browser...")
        await browser.launch()
        print(f"  OK - Browser launched (headless={settings.browser_headless})")

        # 2. Navigate to a test page
        print("\n[2/4] Navigating to example.com...")
        page = await browser.navigate("https://example.com")
        title = await page.title()
        print(f"  OK - Page loaded: '{title}' @ {page.url}")

        # 3. Perceive the page
        print("\n[3/4] Running perception pipeline...")
        state = await perception.perceive(page)
        print(f"  OK - Perception complete:")
        print(f"    - Source: {state.perception_source}")
        print(f"    - Total elements: {state.element_count}")
        print(f"    - Interactable: {len(state.interactable_elements)}")
        print(f"    - Screenshot saved: {state.screenshot_path}")
        print(f"    - URL: {state.url}")
        print(f"    - Title: {state.title}")

        # Print element summary
        print("\n  Interactable elements:")
        for el in state.interactable_elements:
            print(f"    {el.summary()}")

        if not state.interactable_elements:
            print("    (none found - this is normal for example.com)")

        # 4. Test LLM connectivity
        print("\n[4/4] Testing Azure OpenAI connectivity...")
        from src.cognition.llm_client import LLMClient
        llm = LLMClient()
        try:
            response = await llm.chat([
                {"role": "user", "content": "Reply with exactly one word: CONNECTED"}
            ])
            if "CONNECTED" in response.content.upper():
                print(f"  OK - LLM connected: {response.content.strip()}")
                print(f"    Tokens used: {response.usage}")
                print(f"    Latency: {response.latency_ms:.0f}ms")
            else:
                print(f"  WARNING - LLM response: {response.content[:200]}")
                if response.finish_reason == "error":
                    print(f"    ERROR: Check your Azure OpenAI credentials in .env")
        except Exception as e:
            print(f"  FAILED - LLM error: {e}")
        finally:
            await llm.close()

    finally:
        await perception.close()
        await browser.close()

    print("\n" + "=" * 60)
    print("SMOKE TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(smoke_test())
