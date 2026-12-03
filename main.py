"""
Customer Support AI Agent — Completed Implementation
=====================================================
Implements every TODO section of the starter file:

  TODO 1 — BedrockAgentCoreApp instance (module level)
  TODO 2 — Configuration values (GATEWAY_URL, KB_ID, REGION, MEMORY_ID)
  TODO 3 — BedrockModel, MemoryClient, bedrock-agent-runtime client
  TODO 4 — get_namespaces(): strategy type → namespace template
  TODO 5 — MemoryHook: cross-session retrieval + persistence
  TODO 6 — search_knowledge_base(): RAG via the Bedrock Retrieve API
  TODO 7 — calculate_loyalty_discount(): exact math in the Code Interpreter
  TODO 8 — invoke(): agent entrypoint wiring Gateway, KB, memory, browser

Deploy to AgentCore:
  agentcore deploy

Invoke deployed agent:
  agentcore invoke '{"prompt": "Hello", "customer_id": "CUST-123", "session_id": "s1"}'
"""

# ── Imports ───────────────────────────────────────────────────────────────────
from strands import Agent, tool
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from bedrock_agentcore.memory import MemoryClient
from strands.models import BedrockModel
from strands.tools.mcp.mcp_client import MCPClient
from mcp.client.streamable_http import streamable_http_client
import argparse, json
import os, asyncio, boto3
from strands.hooks import (
    HookProvider, AfterInvocationEvent, HookRegistry, MessageAddedEvent,
)
import logging
import uuid
from typing import Dict
from bedrock_agentcore.tools.code_interpreter_client import code_session
from strands_tools.browser import AgentCoreBrowser


logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("CSAI_Agent")

# ── TODO 1 — App Initialisation ───────────────────────────────────────────────
# Exactly one BedrockAgentCoreApp instance per deployment. It registers the
# ASGI server that AgentCore Runtime calls for every incoming request.
app = BedrockAgentCoreApp()


# Suppress interactive tool-consent prompts (required in headless deployments).
os.environ["BYPASS_TOOL_CONSENT"] = "true"


# ── TODO 2 — Configuration ────────────────────────────────────────────────────
# Replace the placeholder strings with your actual AWS resource values.
# You collected these in the infrastructure setup section of the project instructions.
#
# GATEWAY_URL format: https://<alias>.gateway.bedrock-agentcore.<region>.amazonaws.com/mcp
# This starter uses an unsigned MCP connection and therefore assumes the
# project Gateway is configured with the NONE authorizer.
# KB_ID       format: 10-character alphanumeric string from the KB console
# REGION:     your AWS region, e.g. "us-east-1"
# MEMORY_ID   format: shown in the AgentCore Memory console
#
# IMPORTANT: keep these as plain string literals — setup_permissions.py
# reads them out of this file with a simple text scan.

GATEWAY_URL = "https://customersupportgateway-hju82jmuvo.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"
KB_ID       = "IXMW2PWT3S"
REGION      = "us-east-1"
MEMORY_ID   = "CustomerSupportMemory-GDEJ2W4Wnv"


# ── TODO 3 — Model and Clients ────────────────────────────────────────────────
model_id = "global.amazon.nova-2-lite-v1:0"

# BedrockModel wraps the Amazon Nova Lite model behind the Converse API.
model = BedrockModel(model_id=model_id)

# MemoryClient is the high-level client for AgentCore Memory (retrieve + save).
# bedrock-agent-runtime exposes the Knowledge Base Retrieve API used for RAG.
# Both need a valid REGION string — fail with a helpful message if TODO 2
# above has not been completed yet.
try:
    memory_client = MemoryClient(region_name=REGION)
    _bedrock_runtime = boto3.client("bedrock-agent-runtime", region_name=REGION)
except Exception as error:
    raise RuntimeError(
        "Could not create the AWS clients. Fill in REGION (and GATEWAY_URL, "
        "KB_ID, MEMORY_ID) in main.py first — see TODO 2."
    ) from error


# ── TODO 4 — Namespace Helper ─────────────────────────────────────────────────
def get_namespaces(mem_client: MemoryClient, memory_id: str) -> Dict:
    """Return a dict mapping strategy type → namespace template string."""
    strategies = mem_client.get_memory_strategies(memory_id)
    namespaces: Dict = {}

    for strategy in strategies:
        # The API renamed strategy fields over time; support both spellings.
        strategy_type = strategy.get("type") or strategy.get("memoryStrategyType") or "UNKNOWN"

        # Current field name is namespaceTemplates (list of strings); older
        # memory resources used the legacy `namespaces` field instead.
        templates = strategy.get("namespaceTemplates") or []
        if not templates:
            templates = strategy.get("namespaces") or []

        if templates:
            namespaces[strategy_type] = templates[0]

    return namespaces


# ── TODO 5 — Memory Hook ──────────────────────────────────────────────────────
CONTEXT_HEADER = "Customer Context:"


class MemoryHook(HookProvider):
    """Long-term memory hook for the customer support agent.

    Before the model runs, relevant long-term memories are looked up in every
    strategy namespace and prepended to the user message. After the agent
    responds, the completed turn is saved so future sessions can recall it.
    """

    def __init__(
        self,
        actor_id: str,
        session_id: str,
        memory_client: MemoryClient,
        memory_id: str,
    ):
        self.actor_id = actor_id
        self.session_id = session_id
        self.memory_client = memory_client
        self.memory_id = memory_id
        # e.g. {"SEMANTIC": "cs_agent/{actorId}/facts",
        #        "USER_PREFERENCE": "cs_agent/{actorId}/preferences"}
        self.namespaces = get_namespaces(memory_client, memory_id)

    # -- helpers -------------------------------------------------------------

    @staticmethod
    def _plain_text(message: Dict):
        """Return the text of a message's first text block, or None.

        Tool results and non-text blocks (toolUse / toolResult / images) are
        ignored so only real customer or assistant prose counts.
        """
        for block in message.get("content") or []:
            if isinstance(block, dict) and "text" in block and "toolResult" not in block:
                return block["text"]
        return None

    @staticmethod
    def _strip_context_prefix(text: str) -> str:
        """Remove the prepended 'Customer Context:' block from a user message.

        The hook enriches messages with 'Customer Context:\\n<memories>\\n\\n
        <original>'. Only the original query should be stored in memory,
        otherwise retrieved memories would be re-saved every turn.
        """
        if text.startswith(CONTEXT_HEADER):
            parts = text.split("\n\n", 1)
            if len(parts) == 2:
                return parts[1]
        return text

    # -- hooks ---------------------------------------------------------------

    def retrieve_customer_context(self, event: MessageAddedEvent):
        """Retrieve relevant memories and prepend them to the user message."""
        message = event.message

        # Only react to plain-text user messages, never tool results.
        if message.get("role") != "user":
            return
        query = self._plain_text(message)
        if not query:
            return

        lines = []
        for strategy_type, template in self.namespaces.items():
            namespace = template.replace("{actorId}", self.actor_id)
            try:
                memories = self.memory_client.retrieve_memories(
                    memory_id=self.memory_id,
                    namespace=namespace,
                    query=query,
                    top_k=5,
                )
            except Exception as error:
                logger.warning("Memory retrieval failed for %s: %s", namespace, error)
                continue

            for memory in memories:
                text = (memory.get("content") or {}).get("text", "")
                if text:
                    # Tag each memory with the strategy type that produced it.
                    lines.append(f"[{strategy_type}] {text}")

        if lines:
            context = CONTEXT_HEADER + "\n" + "\n".join(lines)
            message["content"][0]["text"] = f"{context}\n\n{query}"

    def save_support_interaction(self, event: AfterInvocationEvent):
        """Save the completed turn to memory after the agent responds."""
        messages = event.agent.messages
        user_query = None
        assistant_response = None

        # Walk backwards: the last plain-text assistant message is the final
        # answer, and the last plain-text user message before it is the query.
        for message in reversed(messages):
            text = self._plain_text(message)
            if text is None:
                continue
            role = message.get("role")
            if role == "assistant" and assistant_response is None:
                assistant_response = text
            elif role == "user" and user_query is None:
                user_query = self._strip_context_prefix(text)
                break

        if not user_query or not assistant_response:
            return

        try:
            self.memory_client.create_event(
                memory_id=self.memory_id,
                actor_id=self.actor_id,
                session_id=self.session_id,
                messages=[(user_query, "USER"), (assistant_response, "ASSISTANT")],
            )
        except Exception as error:
            logger.warning("Failed to save interaction to memory: %s", error)

    def register_hooks(self, registry: HookRegistry) -> None:  # type: ignore
        """Register both memory callbacks."""
        registry.add_callback(MessageAddedEvent, self.retrieve_customer_context)
        registry.add_callback(AfterInvocationEvent, self.save_support_interaction)


# ── TODO 6 — Knowledge Base Tool ─────────────────────────────────────────────
@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the Amazon product catalog and support knowledge base.
    Use this for product specifications, return policies, warranty
    information, loyalty program details, and order status definitions.

    Args:
        query: The question or topic to search for

    Returns:
        Relevant information retrieved from the knowledge base
    """
    # Guard clause: fail with a clear message when the KB is not configured.
    if not KB_ID or KB_ID.startswith("<"):
        return (
            "Knowledge base not configured. Set KB_ID in main.py to your "
            "Knowledge Base ID, then redeploy the agent."
        )

    try:
        response = _bedrock_runtime.retrieve(
            knowledgeBaseId=KB_ID,
            retrievalQuery={"text": query},
            retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 5}},
        )
    except Exception as error:
        logger.warning("Knowledge Base retrieve failed: %s", error)
        return f"Knowledge base search failed: {error}"

    results = response.get("retrievalResults", [])
    if not results:
        return "No relevant information found in the knowledge base for that question."

    # Join the retrieved chunks into one formatted string for the model.
    chunks = [
        result["content"]["text"]
        for result in results
        if result.get("content", {}).get("text")
    ]
    if not chunks:
        return "No relevant information found in the knowledge base for that question."
    return "\n---\n".join(chunks)


# ── TODO 7 — Loyalty Discount Tool (Code Interpreter) ────────────────────────
# Business rules (from the loyalty program section of the knowledge base):
#   • Earning: 1 point per $1 (standard), 2x for devices, 5x for Amazon Fresh
#   • Redeeming: 100 points = $1, minimum redemption 500 points
#   • Redemption is floored to the nearest 500 and capped at 50% of the order
#   • Tier discounts: Silver 0%, Gold 10%, Platinum 15% — applied to the
#     subtotal that remains after points are redeemed

@tool
def calculate_loyalty_discount(
    loyalty_points: int,
    tier: str,
    order_total: float,
    product_category: str = "standard",
) -> str:
    """
    Calculate the loyalty discount for a customer order using the
    AgentCore Code Interpreter. Runs exact arithmetic in a secure sandbox.

    Args:
        loyalty_points:   Customer's current points balance
        tier:             Customer tier — Silver, Gold, or Platinum
        order_total:      Order total in USD
        product_category: standard, device, or fresh

    Returns:
        Full discount breakdown and final price
    """
    # Self-contained program: the sandbox receives the business rules and the
    # injected arguments, computes everything, and prints a JSON result.
    code = f'''
import json, math

# Business rules encoded here so the sandbox is fully self-contained.
earn_rates = {{"standard": 1, "device": 2, "fresh": 5}}
tier_rates = {{"Silver": 0.00, "Gold": 0.10, "Platinum": 0.15}}

loyalty_points    = {int(loyalty_points)}
tier              = {str(tier)!r}
order_total       = {float(order_total)!r}
product_category  = {str(product_category).lower()!r}

tier_rate   = tier_rates.get(tier, 0.00)
earn_rate   = earn_rates.get(product_category, 1)

# Redeemable points: minimum 500, floored to the nearest 500, and never
# worth more than 50% of the order (100 points = $1).
points_cap      = (math.floor(order_total * 0.50 * 100) // 500) * 500
points_redeemed = (loyalty_points // 500) * 500
points_redeemed = max(min(points_redeemed, points_cap), 0)
if points_redeemed < 500:
    points_redeemed = 0

points_value            = points_redeemed / 100.0
subtotal_after_points   = max(order_total - points_value, 0.0)
tier_discount_amount    = round(subtotal_after_points * tier_rate, 2)
final_total             = round(subtotal_after_points - tier_discount_amount, 2)
points_earned           = int(round(order_total * earn_rate))
remaining_points        = loyalty_points - points_redeemed + points_earned
total_savings           = round(points_value + tier_discount_amount, 2)

result = {{
    "order_total":             round(order_total, 2),
    "points_redeemed":         points_redeemed,
    "points_discount_value":   round(points_value, 2),
    "tier_discount_pct":       round(tier_rate * 100, 1),
    "tier_discount_amount":    tier_discount_amount,
    "subtotal_after_points":   round(subtotal_after_points, 2),
    "final_total":             final_total,
    "total_savings":           total_savings,
    "points_earned":           points_earned,
    "remaining_points":        remaining_points,
    "tier":                    tier,
    "product_category":        product_category,
}}
print(json.dumps(result))
'''

    try:
        # Run the program in the secure AgentCore code sandbox.
        with code_session(REGION) as interpreter:
            response = interpreter.invoke(
                "executeCode",
                {"code": code, "language": "python", "clearContext": True},
            )

        for event in response.get("stream", []):
            if "result" in event:
                result = event["result"]
                if result.get("isError"):
                    raise RuntimeError(json.dumps(result, default=str))
                return json.dumps(result, default=str)

        raise RuntimeError("Code Interpreter returned no result event")

    except Exception as error:
        # Fallback: when the sandbox is unavailable, at least apply the tier
        # discount locally so the customer still gets a useful answer.
        logger.warning("Code Interpreter unavailable (%s); using fallback", error)
        tier_rates = {"Silver": 0.00, "Gold": 0.10, "Platinum": 0.15}
        tier_rate = tier_rates.get(str(tier).title(), 0.00)
        discount_amount = round(float(order_total) * tier_rate, 2)
        final_total = round(float(order_total) - discount_amount, 2)
        return json.dumps(
            {
                "points_redeemed": 0,
                "tier_discount_pct": round(tier_rate * 100, 1),
                "tier_discount_amount": discount_amount,
                "final_total": final_total,
                "remaining_points": int(loyalty_points),
                "note": "Tier discount only — Code Interpreter was unavailable.",
            },
            default=str,
        )


# ── TODO 8 — Agent Entrypoint ─────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a friendly, professional customer support assistant for an \
online electronics retailer. You help customers with order tracking, returns and \
refunds, product questions, loyalty rewards, and general troubleshooting.

How to choose tools:
- Order status, tracking numbers, delivery estimates, or customer profiles: use the \
order tools provided by the Gateway (get_order, get_customer_orders, get_customer).
- Starting a refund, checking refund status, or providing a return label: use the \
refund tools provided by the Gateway (initiate_refund, check_refund_status, \
get_return_label).
- Product specs, prices, warranty, return windows, refund timelines, or loyalty \
program rules: use search_knowledge_base.
- Exact loyalty discount or points math: always use calculate_loyalty_discount. \
Never do discount arithmetic in your head.
- Current information from a live external web page: use the browser tool.

Guidelines:
- If a "Customer Context:" block is present in the user message, use it to \
personalize your answer (name, tier, preferences).
- Answer with the concrete facts from tool results (IDs, statuses, dates, amounts). \
Never invent order IDs, prices, or policy details.
- Keep responses concise and structured; prefer short bullet lists over long prose.
- If a tool fails or returns nothing, say so honestly and suggest a next step."""


@app.entrypoint
async def invoke(payload, context=None):
    """
    Main handler called by AgentCore for every incoming request.

    Expected payload keys:
      prompt      (str, required) — the customer's message
      customer_id (str, optional) — unique customer identifier
      session_id  (str, optional) — session identifier; generated if absent
    """
    try:
        user_input = payload.get("prompt") or payload.get("user_input") or ""
        actor_id = payload.get("customer_id") or "guest"
        session_id = payload.get("session_id") or str(uuid.uuid4())

        if not user_input:
            return "No prompt found in the request. Send {\"prompt\": \"...\"}."

        # Per-request hook bound to this customer and session.
        hook = MemoryHook(
            actor_id=actor_id,
            session_id=session_id,
            memory_client=memory_client,
            memory_id=MEMORY_ID,
        )

        # Live web access through the AgentCore Browser sandbox.
        agent_core_browser = AgentCoreBrowser(region=REGION)

        tools = [search_knowledge_base, calculate_loyalty_discount, agent_core_browser.browser]

        # Connect to the AgentCore Gateway and load its MCP tools. The session
        # stays open inside the `with` block so the agent can call the tools.
        gateway_client = MCPClient(lambda: streamable_http_client(GATEWAY_URL))
        with gateway_client:
            gateway_tools = gateway_client.list_tools_sync()
            tools.extend(gateway_tools)

            agent = Agent(
                model=model,
                tools=tools,
                system_prompt=SYSTEM_PROMPT,
                hooks=[hook],
            )

            result = await agent.invoke_async(user_input)

            # Return the text from the first text content block of the response.
            for block in result.message.get("content", []):
                if isinstance(block, dict) and "text" in block:
                    return block["text"]
            return json.dumps(result.message, default=str)

    except Exception as error:
        logger.exception("Agent invocation failed")
        return f"Sorry — the assistant ran into a problem: {error}"


# ── CLI entry point (do not modify) ──────────────────────────────────────────
def main():
    """Run one invocation from the command line for local testing."""
    parser = argparse.ArgumentParser()
    parser.add_argument("payload", type=str)
    args = parser.parse_args()
    response = asyncio.run(invoke(json.loads(args.payload)))
    print(response)


if __name__ == "__main__":
    app.run()
    # Uncomment the line below and comment app.run() for local CLI testing:
    # main()

if __name__ == "__main__":
    app.run()
    # Uncomment the line below and comment app.run() for local CLI testing:
    # main()
