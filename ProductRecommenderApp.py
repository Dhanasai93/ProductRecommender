import os
import json
import asyncio
import streamlit as st
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.messages import TextMessage, ToolCallRequestEvent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.tools.mcp import StreamableHttpServerParams, mcp_server_tools
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

PRODUCT_SERVER_URL = "http://127.0.0.1:8002/mcp"

AVATARS = {"Spec_Advisor": "🧠", "Product_Expert": "🛒"}
TITLES = {"Spec_Advisor": "Recommended specifications", "Product_Expert": "Product comparison and pick"}


# ---------------------------------------------------------------
# 1. Sidebar catalog: the page calls the MCP list_products tool
# ---------------------------------------------------------------
async def fetch_products():
    async with streamablehttp_client(PRODUCT_SERVER_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("list_products", arguments={})
            return json.loads(result.content[0].text)["products"]


@st.cache_data(ttl=60)  # ask the server again at most once a minute
def load_products():
    return asyncio.run(fetch_products())


# ---------------------------------------------------------------
# 2. The AI team. Product_Expert calls MCP tools by itself.
# ---------------------------------------------------------------
async def ask_team(customer_need):
    model_client = OpenAIChatCompletionClient(
        model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": True,
            "family": "unknown",
        },
        include_name_in_message=False,
    )

    # Load the tools from the MCP server (list_products, search_products)
    mcp_tools = await mcp_server_tools(StreamableHttpServerParams(url=PRODUCT_SERVER_URL))

    spec_advisor = AssistantAgent(
        name="Spec_Advisor",
        model_client=model_client,
        system_message="""
        You are a laptop specification expert.
        Read the customer's need and give short bullet points for:
        - Recommended laptop specifications
        - Minimum RAM (a number in GB)
        - Suitable processor
        - Storage (a number in GB)
        - Dedicated graphics card needed? (yes or no)
        Explain each in one simple line. Do not name any products.
        """,
    )

    product_expert = AssistantAgent(
        name="Product_Expert",
        model_client=model_client,
        tools=mcp_tools,               # <- the agent can call MCP tools
        reflect_on_tool_use=True,      # <- after the tool answers, write a reply
        max_tool_iterations=3,         # <- may search again if nothing is found
        system_message="""
        You are a product expert for our e-commerce website.
        1. Call the search_products tool. Fill its filters from the customer's
           budget and preferences and from the Spec_Advisor's specifications.
        2. If the tool finds 0 laptops, call it again with relaxed filters
           (for example a lower RAM or storage limit) and tell the customer what you relaxed.
        3. Compare the laptops the tool returned in a markdown table
           (Name, Price, Processor, RAM, Storage, Graphics, Weight).
        4. Write "Best pick:" with one laptop and 2 lines on why.
        Only recommend laptops returned by the tool. Never invent products or prices.
        """,
    )

    team = RoundRobinGroupChat(participants=[spec_advisor, product_expert], max_turns=2)

    try:
        result = await team.run(task=customer_need)
    finally:
        await model_client.close()

    # Collect what to show: agent replies + the tool calls the agent made
    replies = []
    for m in result.messages:
        if isinstance(m, ToolCallRequestEvent):
            for call in m.content:
                args = json.loads(call.arguments or "{}")
                args_text = ", ".join(f"{k}={v}" for k, v in args.items())
                replies.append({"role": "tool", "name": m.source,
                                "content": f"🔧 Called MCP tool `{call.name}({args_text})`"})
        elif isinstance(m, TextMessage) and m.source != "user":
            replies.append({"role": "assistant", "name": m.source, "content": m.content})
    return replies


# ---------------------------------------------------------------
# 3. Turn the form answers into one sentence for the AI
# ---------------------------------------------------------------
def build_customer_need(user_type, budget, usage, min_ram, min_storage,
                        processor_pref, light_weight, extra):
    parts = [
        f"I am looking for a laptop for: {user_type}.",
        f"My budget is Rs. {budget:,}.",
        f"I will use it for: {', '.join(usage)}.",
        f"I need at least {min_ram} RAM and {min_storage} storage.",
    ]
    if processor_pref != "No preference":
        parts.append(f"I prefer an {processor_pref} processor.")
    if light_weight:
        parts.append("I carry it every day, so light weight is important.")
    if extra.strip():
        parts.append(extra.strip())
    return " ".join(parts)


def show_message(msg):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    elif msg["role"] == "tool":
        st.caption(msg["content"])
    else:
        with st.chat_message("assistant", avatar=AVATARS.get(msg["name"], "🤖")):
            st.markdown(f"**{TITLES.get(msg['name'], msg['name'])}**")
            st.markdown(msg["content"])


# ---------------------------------------------------------------
# 4. The web page
# ---------------------------------------------------------------
st.set_page_config(page_title="Laptop finder", page_icon="💻", layout="wide")

st.title("💻 Find the right laptop")
st.caption("Fill in the form below. Two AI advisors will suggest specs and search our store for you.")

if not os.environ.get("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not set. Add it as a Codespaces secret, or set it in your terminal, then restart the app.")
    st.stop()

try:
    products = load_products()
except Exception:
    st.error("Can't reach the product server. Start it in another terminal with: python product_server.py")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

# Sidebar: product catalog from MCP
with st.sidebar:
    st.subheader("Laptops in stock")
    st.caption("Loaded from the MCP product server")
    st.dataframe(
        [{"Name": p["name"], "Price (Rs.)": p["price"], "Processor": p["processor"],
          "RAM (GB)": p["ram_gb"], "Storage (GB)": p["storage_gb"],
          "Graphics": p["gpu"], "Weight (kg)": p["weight_kg"]} for p in products],
        hide_index=True, use_container_width=True,
    )
    if st.button("Refresh products"):
        load_products.clear()
        st.rerun()
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

# ---- Customer form ----
customer_need = None

with st.expander("Tell us what you need", expanded=not st.session_state.history):
    with st.form("need_form"):
        col1, col2 = st.columns(2)

        with col1:
            user_type = st.selectbox(
                "Who is the laptop for?",
                ["Student (BTech / college)", "Student (school)", "Working professional",
                 "Office / business use", "Gamer", "Other"],
            )
            budget = st.slider("Budget (Rs.)", min_value=30000, max_value=100000,
                               value=60000, step=1000)
            usage = st.multiselect(
                "What will you use it for?",
                ["Python programming", "Machine learning basics", "Deep learning",
                 "Gaming", "Video editing", "Notes and browsing", "Office work (Excel, Word)"],
                default=["Python programming"],
            )

        with col2:
            min_ram = st.select_slider("Minimum RAM", options=["4 GB", "8 GB", "16 GB", "32 GB"],
                                       value="8 GB")
            min_storage = st.selectbox("Minimum storage", ["256 GB SSD", "512 GB SSD", "1 TB SSD"],
                                       index=1)
            processor_pref = st.radio("Processor preference", ["No preference", "Intel", "AMD"],
                                      horizontal=True)
            light_weight = st.checkbox("I carry it every day (light weight matters)")

        extra = st.text_area("Anything else? (optional)",
                             placeholder="For example: long battery life, good keyboard")

        submitted = st.form_submit_button("Get recommendation", type="primary")

    if submitted:
        if not usage:
            st.warning("Pick at least one use so the advisors know what you need.")
        else:
            customer_need = build_customer_need(user_type, budget, usage, min_ram, min_storage,
                                                processor_pref, light_weight, extra)

typed = st.chat_input("Or type your need in your own words")
if typed:
    customer_need = typed

# ---- Show earlier messages ----
for msg in st.session_state.history:
    show_message(msg)

# ---- Run the AI team for a new request ----
if customer_need:
    user_msg = {"role": "user", "content": customer_need}
    st.session_state.history.append(user_msg)
    show_message(user_msg)

    with st.spinner("The advisors are searching our store..."):
        try:
            replies = asyncio.run(ask_team(customer_need))
        except Exception as error:
            st.error(f"Could not get a recommendation: {error}")
            replies = []

    for msg in replies:
        st.session_state.history.append(msg)
        show_message(msg)