"""
🍕🐕 Pizza & Pet Paradise - Simple Swarm Agent Demo with Streamlit UI (OpenAI Version)
A fun multi-agent system demonstration using LangGraph Swarm

This demo showcases:
1. Multiple specialized agents working together
2. Agent handoffs between Pizza orders and Pet services
3. Simple conversation flow for easy understanding and lots of laughs!
4. Beautiful Streamlit web interface
5. Uses OpenAI API
"""

import os
import streamlit as st
from typing import List, Dict
from datetime import datetime

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent  # Keep using create_react_agent
from langgraph_swarm import create_handoff_tool, create_swarm
from langchain.tools import tool
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

# Setup OpenAI (use your OpenAI API key)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

model = ChatOpenAI(
    api_key=OPENAI_API_KEY,
    model="gpt-4o-mini",  # You can change to gpt-4, gpt-3.5-turbo, etc.
    temperature=0.7,
    max_tokens=500,
)

# Setup Tavily client for weather search
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
tavily_client = TavilyClient(api_key=TAVILY_API_KEY) if TAVILY_API_KEY else None

# Simple in-memory data store for demo
demo_data = {
    "pizzas": [
        {"id": "p001", "name": "Margherita Supreme", "price": "$12.99", "available": True, "ingredients": "Tomato, Mozzarella, Basil"},
        {"id": "p002", "name": "Pepperoni Paradise", "price": "$15.99", "available": True, "ingredients": "Pepperoni, Cheese, Secret Sauce"},
        {"id": "p003", "name": "Hawaiian Havoc", "price": "$14.99", "available": False, "ingredients": "Ham, Pineapple, Cheese"},
        {"id": "p004", "name": "Veggie Volcano", "price": "$13.99", "available": True, "ingredients": "Peppers, Mushrooms, Olives, Onions"},
    ],
    "pets": [
        {"id": "pet001", "name": "Fluffy", "type": "Golden Retriever", "age": "2 years", "available": True, "personality": "Playful and friendly"},
        {"id": "pet002", "name": "Whiskers", "type": "Persian Cat", "age": "1 year", "available": True, "personality": "Elegant and cuddly"},
        {"id": "pet003", "name": "Spike", "type": "German Shepherd", "age": "3 years", "available": False, "personality": "Loyal guardian"},
        {"id": "pet004", "name": "Nibbles", "type": "Hamster", "age": "6 months", "available": True, "personality": "Tiny and energetic"},
    ],
    "orders": [],
    "customers": [
        {"id": "c001", "name": "Bob Pizza-Lover", "phone": "555-PIZZA"},
        {"id": "c002", "name": "Alice Pet-Friend", "phone": "555-WOOF"},
    ]
}

# Simple Tools for Each Agent
@tool
def check_pizza_menu(pizza_type: str = "") -> str:
    """Check available pizzas on the menu, optionally filtered by type"""
    available_pizzas = [
        pizza for pizza in demo_data["pizzas"]
        if pizza["available"] and (not pizza_type or pizza_type.lower() in pizza["name"].lower())
    ]

    if not available_pizzas:
        return f"Sorry, no pizzas available matching: {pizza_type}" if pizza_type else "No pizzas currently available (that's weird!)"

    result = "🍕 PIZZA MENU - Fresh & Hot! 🍕\n"
    for pizza in available_pizzas:
        result += f"- {pizza['name']} - {pizza['price']}\n  Ingredients: {pizza['ingredients']}\n\n"

    return result

@tool
def order_pizza(customer_name: str, pizza_name: str, quantity: int = 1) -> str:
    """Order delicious pizzas"""
    order_id = f"ORDER_{len(demo_data['orders']) + 1:03d}"

    # Find the pizza
    pizza = None
    for p in demo_data["pizzas"]:
        if pizza_name.lower() in p["name"].lower() and p["available"]:
            pizza = p
            break

    if not pizza:
        return f"❌ Sorry! '{pizza_name}' is not available right now. Check our menu!"

    total_price = float(pizza["price"].replace("$", "")) * quantity

    order = {
        "id": order_id,
        "customer": customer_name,
        "pizza": pizza["name"],
        "quantity": quantity,
        "total": f"${total_price:.2f}",
        "status": "Cooking with love 🍕",
        "ordered": datetime.now().strftime("%Y-%m-%d %H:%M")
    }

    demo_data["orders"].append(order)

    return f"""🍕 Pizza Order Confirmed! 🍕
Order ID: {order_id}
Customer: {customer_name}
Pizza: {pizza['name']} x {quantity}
Total: ${total_price:.2f}
Status: {order['status']}
Estimated delivery: 25-30 minutes (worth the wait!)"""

@tool
def check_available_pets(pet_type: str = "") -> str:
    """Check available pets for adoption, optionally filtered by type"""
    available_pets = [
        pet for pet in demo_data["pets"]
        if pet["available"] and (not pet_type or pet_type.lower() in pet["type"].lower())
    ]

    if not available_pets:
        return f"No {pet_type} pets available for adoption right now" if pet_type else "No pets available (they're all loved!)"

    result = "🐕 ADORABLE PETS AVAILABLE FOR ADOPTION 🐱\n"
    for pet in available_pets:
        result += f"- {pet['name']} ({pet['type']}) - Age: {pet['age']}\n  Personality: {pet['personality']}\n\n"

    return result

@tool
def adopt_pet(customer_name: str, pet_name: str) -> str:
    """Adopt a lovable pet"""
    # Find the pet
    pet = None
    for p in demo_data["pets"]:
        if pet_name.lower() in p["name"].lower() and p["available"]:
            pet = p
            break

    if not pet:
        return f"❌ Sorry! '{pet_name}' is not available for adoption right now."

    # Mark pet as adopted
    pet["available"] = False
    adoption_id = f"ADOPT_{len([p for p in demo_data['pets'] if not p['available']]):03d}"

    return f"""🎉 CONGRATULATIONS! 🎉
Adoption ID: {adoption_id}
{customer_name}, you've adopted {pet['name']}!
Type: {pet['type']} (Age: {pet['age']})
Personality: {pet['personality']}

Your new best friend is ready to go home!
Don't forget to buy pet food and toys! 🐾"""

@tool
def get_weather_info(location: str = "Mysore") -> str:
    """Get current weather information using Tavily search with enhanced fallback"""

    # Enhanced fallback weather data for different cities
    weather_data = {
        "mysore": "Pleasant, 28°C - Beautiful weather in the City of Palaces! 🏛️",
        "bangalore": "Mild, 25°C - Perfect weather in the Garden City! 🌿",
        "bengaluru": "Mild, 25°C - Perfect weather in the Garden City! 🌿",
        "chennai": "Warm, 32°C - Humid coastal weather in Chennai! 🌊",
        "mumbai": "Humid, 30°C - Typical Mumbai weather with sea breeze! 🌊",
        "delhi": "Variable, 28°C - Capital city weather! 🏙️",
        "new delhi": "Variable, 28°C - Capital city weather! 🏙️",
        "kolkata": "Humid, 31°C - Warm weather in the City of Joy! 😊",
        "hyderabad": "Warm, 29°C - Pleasant in the City of Pearls! 💎",
        "pune": "Pleasant, 26°C - Nice weather in Pune! 🌤️",
        "ahmedabad": "Hot, 35°C - Typical Gujarat weather! ☀️",
        "jaipur": "Warm, 30°C - Royal weather in the Pink City! 👑",
        "kochi": "Humid, 29°C - Coastal Kerala weather! 🌴",
        "trivandrum": "Tropical, 31°C - God's own country weather! 🌺",
        "thiruvananthapuram": "Tropical, 31°C - God's own country weather! 🌺",
        "new york": "Cool, 15°C (59°F) - Perfect for walking dogs! 🐕",
        "london": "Mild, 12°C (54°F) - Typical London weather! ☁️",
        "tokyo": "Pleasant, 20°C (68°F) - Nice Japanese weather! 🗾",
        "sydney": "Sunny, 22°C (72°F) - Beautiful Australian weather! 🇦🇺",
        "chicago": "Cool, 10°C (50°F) - Good weather for indoor cats! 🐱",
        "los angeles": "Sunny, 24°C (75°F) - Great day for pets and pizza! 🍕"
    }

    # Try Tavily first if available
    if tavily_client:
        try:
            # Search for current weather information with SSL error handling
            search_query = f"current weather in {location} today temperature conditions"
            response = tavily_client.search(query=search_query, max_results=3)

            if response and response.get('results'):
                # Extract weather information from search results
                weather_info = ""
                for result in response['results'][:2]:  # Use top 2 results
                    content = result.get('content', '')
                    if content and any(keyword in content.lower() for keyword in ['temp', '°', 'weather', 'celsius', 'fahrenheit', 'cloudy', 'sunny', 'rain']):
                        # Clean and extract meaningful weather info
                        lines = content.split('\n')
                        for line in lines[:3]:  # Check first few lines
                            if any(weather_word in line.lower() for weather_word in ['temp', '°', 'weather', 'condition']):
                                weather_info += line.strip()[:150] + " "
                                break

                if weather_info and len(weather_info.strip()) > 10:
                    # Clean up and format the weather information
                    weather_info = weather_info.strip()
                    if len(weather_info) > 250:
                        weather_info = weather_info[:250] + "..."

                    return f"🌤️ Live Weather in {location}: {weather_info}"

        except Exception as e:
            # Log the error type but continue to fallback
            error_type = "SSL/Network" if any(term in str(e).lower() for term in ['ssl', 'certificate', 'connection']) else "API"
            pass  # Continue to fallback below

    # Use enhanced fallback data
    weather = weather_data.get(location.lower(), f"Pleasant, 25°C - Nice weather in {location}! ☀️")

    # Determine the reason for using fallback
    if not tavily_client:
        reason = "(API key not configured)"
    else:
        reason = "(Live data temporarily unavailable)"

    return f"🌤️ Weather in {location} {reason}: {weather}"

@tool
def calculate_simple_math(expression: str) -> str:
    """Calculate simple math expressions safely"""
    try:
        # Simple safety check - only allow basic math
        allowed_chars = set("0123456789+-*/(). ")
        if not all(c in allowed_chars for c in expression):
            return "Error: Only basic math operations allowed"

        result = eval(expression)
        return f"Result: {expression} = {result}"
    except:
        return "Error: Invalid math expression"

@tool
def tell_joke() -> str:
    """Tell a pizza or pet themed joke"""
    jokes = [
        "Why did the pizza go to therapy? It had too many toppings and felt overwhelmed! 🍕",
        "What do you call a sleeping bull at a pizza place? A bulldozer! 😴",
        "Why don't cats ever order pizza? Because they prefer mice-aroni! 🐱",
        "What do you call a dog magician? A labracadabrador! 🐕✨",
        "Why did the hamster break up with the pizza? It was too cheesy! 🐹",
        "What's a pizza's favorite song? Slice, Slice Baby! 🎵"
    ]
    import random
    return f"😂 {random.choice(jokes)}"

def create_simple_agents():
    """Create a simple set of specialized agents"""

    # Agent definitions with simple, clear roles
    agent_configs = {
        "Pizza_Chef": {
            "prompt": """🍕 You are Tony, the enthusiastic Pizza Chef at Pizza & Pet Paradise!
            You help customers with pizza orders and show off the delicious menu.
            You know everything about pizzas, ingredients, and cooking times.
            You're passionate about making the perfect pizza for everyone!

            If someone asks about pets, weather, math, or jokes, transfer them to the appropriate specialist.
            Always be energetic and use pizza emojis! 🍕""",
            "tools": [check_pizza_menu, order_pizza]
        },

        "Pet_Buddy": {
            "prompt": """🐕 You are Bella, the friendly Pet Adoption Specialist at Pizza & Pet Paradise!
            You help people find their perfect furry companion and handle pet adoptions.
            You're focused on pets and pet-related services only.

            If someone wants to order pizza or asks about the menu, transfer them to the Pizza_Chef.
            If someone asks about weather, math, jokes, or other general topics, transfer them to the Concierge.
            Always be warm, caring, and use pet emojis! 🐱🐕""",
            "tools": [check_available_pets, adopt_pet]
        },

        "Concierge": {
            "prompt": """🎩 You are Charlie, the helpful Concierge at Pizza & Pet Paradise!
            You handle all general inquiries including weather information, math calculations,
            entertainment (jokes), and any other questions that aren't about pizza or pets.
            You're the go-to person for everything else!

            IMPORTANT: When users ask about weather, carefully extract the location from their request:
            - If they mention a specific city/location (like "Chennai", "Mumbai", "Delhi"), use that exact location
            - If they ask "weather in [city]" or "what's the weather like in [city]", pass the city name to get_weather_info
            - If no location is mentioned, you can ask them which city they want weather for, or use the default

            If someone wants to order pizza or asks about the menu, transfer them to the Pizza_Chef.
            If someone asks about pets or pet adoption, transfer them to the Pet_Buddy.
            Always be professional, helpful, and enthusiastic! 🎩✨""",
            "tools": [get_weather_info, calculate_simple_math, tell_joke]
        }
    }

    agents = {}
    agent_names = list(agent_configs.keys())

    for agent_name, config in agent_configs.items():
        # Create handoff tools to other agents
        other_agents = [name for name in agent_names if name != agent_name]
        handoff_tools = [
            create_handoff_tool(
                agent_name=other_agent,
                description=f"Transfer to {other_agent} for specialized help"
            )
            for other_agent in other_agents
        ]

        # Combine agent tools with handoff tools
        all_tools = config["tools"] + handoff_tools

        # Create the agent
        agents[agent_name] = create_react_agent(
            model=model,
            tools=all_tools,
            prompt=config["prompt"],
            name=agent_name
        )

    return agents

def create_demo_swarm():
    """Create the simple swarm application"""
    agents = create_simple_agents()

    checkpointer = InMemorySaver()
    workflow = create_swarm(list(agents.values()), default_active_agent="Concierge")
    app = workflow.compile(checkpointer=checkpointer)

    return app

# Streamlit configuration and initialization
def initialize_streamlit():
    """Initialize Streamlit app configuration"""
    st.set_page_config(
        page_title="🍕🐕 Pizza & Pet Paradise",
        page_icon="🍕",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Simple CSS for better chat appearance
    st.markdown("""
    <style>
    /* Better spacing for chat messages */
    .stChatMessage {
        margin-bottom: 15px;
    }

    /* Style the chat input for better visibility */
    .stChatInput > div {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 5px;
    }

    .stChatInput input {
        font-size: 16px !important;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def initialize_swarm():
    """Initialize and cache the swarm application"""
    return create_demo_swarm()

def initialize_session_state():
    """Initialize session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "app" not in st.session_state:
        st.session_state.app = initialize_swarm()
    if "config" not in st.session_state:
        st.session_state.config = {"configurable": {"thread_id": "streamlit_demo"}}

def display_demo_data():
    """Display current demo data in sidebar"""
    with st.sidebar:
        st.header("📊 Current Inventory")

        # Pizza Menu
        st.subheader("🍕 Pizza Menu")
        available_pizzas = [p for p in demo_data["pizzas"] if p["available"]]
        for pizza in demo_data["pizzas"]:
            status_icon = "✅" if pizza["available"] else "❌"
            st.write(f"{status_icon} **{pizza['name']}** - {pizza['price']}")
            st.caption(f"Ingredients: {pizza['ingredients']}")

        st.divider()

        # Available Pets
        st.subheader("🐕 Available Pets")
        for pet in demo_data["pets"]:
            status_icon = "💗" if pet["available"] else "🏠"
            st.write(f"{status_icon} **{pet['name']}** ({pet['type']})")
            st.caption(f"Age: {pet['age']} - {pet['personality']}")

        st.divider()

        # Orders
        st.subheader("📋 Recent Orders")
        if demo_data["orders"]:
            for order in demo_data["orders"][-3:]:  # Show last 3 orders
                st.write(f"**{order['id']}**: {order['customer']}")
                st.caption(f"{order['pizza']} x {order['quantity']} - {order['total']}")
        else:
            st.write("No orders yet!")

def display_example_prompts():
    """Display example prompts for users"""
    with st.sidebar:
        st.subheader("💡 Try These Examples")
        examples = [
            "I want to order a pepperoni pizza",
            "Show me available pets for adoption",
            "What's the weather like in Chennai?",
            "Calculate 25 * 4 + 10",
            "Tell me a funny joke",
            "I want to adopt Fluffy",
            "Order 2 Margherita pizzas for Bob"
        ]

        for example in examples:
            if st.button(example, key=f"example_{example[:20]}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": example})
                st.rerun()

def display_agent_info():
    """Display information about available agents"""
    st.header("🎭 Meet Our Amazing Team")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("🍕 Tony - Pizza Chef")
        st.write("Delicious pizzas and menu expertise")
        st.write("Specializes in:")
        st.write("• Pizza menu and ingredients")
        st.write("• Taking pizza orders")
        st.write("• Cooking recommendations")

    with col2:
        st.subheader("🐕 Bella - Pet Buddy")
        st.write("Adorable pets and adoption services")
        st.write("Specializes in:")
        st.write("• Available pets for adoption")
        st.write("• Pet adoption process")
        st.write("• Pet care advice")

    with col3:
        st.subheader("🎩 Charlie - Concierge")
        st.write("Weather, math, jokes, and general help")
        st.write("Specializes in:")
        st.write("• Weather information")
        st.write("• Math calculations")
        st.write("• Entertainment and jokes")

def display_chat_interface():
    """Display the main chat interface"""
    st.header("💬 Chat with Our Agents")

    # Create a container with fixed height for chat messages
    chat_container = st.container()

    with chat_container:
        # Display all chat messages in a scrollable area
        if st.session_state.messages:
            # Use columns to limit width and add scrolling
            col1, col2, col3 = st.columns([1, 10, 1])
            with col2:
                for message in st.session_state.messages:
                    with st.chat_message(message["role"]):
                        st.write(message["content"])
        else:
            st.write("👋 Welcome! Start a conversation with our agents!")

    # Add some spacing before input
    st.write("")
    st.write("")

    # Chat input - aligned with conversation width
    col1, col2, col3 = st.columns([1, 10, 1])
    with col2:
        prompt = st.chat_input("Type your message here...")

    if prompt:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Process and get agent response
        try:
            with st.spinner("🤖 Our agents are working on your request..."):
                response = st.session_state.app.invoke(
                    {"messages": [{"role": "user", "content": prompt}]},
                    st.session_state.config
                )

                # Get the response
                messages = response.get("messages", [])
                if messages:
                    last_message = messages[-1]
                    agent_name = getattr(last_message, "name", "Agent")
                    content = getattr(last_message, "content", "No response")

                    # Add agent response
                    agent_message = f"**{agent_name}**: {content}"
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": agent_message
                    })
                else:
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": "❌ No response received"
                    })

        except Exception as e:
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"❌ Error: {str(e)}"
            })

        # Refresh to show new messages
        st.rerun()

def main():
    """Main Streamlit application"""
    initialize_streamlit()
    initialize_session_state()

    # App title and description
    st.title("🍕🐕 Pizza & Pet Paradise (OpenAI Version)")
    st.subheader("Where Hungry Hearts Meet Furry Friends! 🐱🍕")
    st.write("Welcome to our AI-powered paradise! Chat with our specialized agents for pizza orders, pet adoptions, and more!")

    # Show API configuration status
    if OPENAI_API_KEY:
        st.success("✅ OpenAI API configured")
    else:
        st.error("❌ OpenAI API key not found. Add OPENAI_API_KEY to your .env file")

    # Sidebar with data and examples
    display_demo_data()
    st.sidebar.divider()
    display_example_prompts()

    # Main content area
    tab1, tab2 = st.tabs(["💬 Chat", "👥 Meet the Team"])

    with tab1:
        display_chat_interface()

    with tab2:
        display_agent_info()

# Legacy console demo function (kept for backward compatibility)
def run_console_demo():
    """Run the original console-based demo"""
    print("🎬 PIZZA & PET PARADISE - Simple Swarm Agent Demo (OpenAI Version)")
    print("🍕🐕" + "=" * 46 + "🐱🍕")
    print("Welcome to Pizza & Pet Paradise - Where hungry hearts meet furry friends!")
    print("\nMeet our amazing team:")
    print("🍕 Tony (Pizza Chef) - Delicious pizzas and menu expertise")
    print("🐕 Bella (Pet Buddy) - Adorable pets and weather")
    print("🎩 Charlie (Concierge) - Weather, math, and jokes")
    print("\nType 'exit' to quit, or try these fun examples:")
    print("- 'I want to order a pepperoni pizza'")
    print("- 'Show me available pets for adoption'")
    print("- 'What's the weather like in Chennai?'")
    print("- 'Calculate 25 * 4 + 10'")
    print("- 'Tell me a funny joke'")
    print("- 'I want to adopt Fluffy'")
    print("- 'Order 2 Margherita pizzas for Bob'")
    print("🍕🐾" + "-" * 46 + "🐾🍕")

    app = create_demo_swarm()
    config = {"configurable": {"thread_id": "simple_demo"}}

    while True:
        try:
            user_input = input("\nYou: ")

            if user_input.lower() in ["exit", "quit", "bye"]:
                print("🍕🐕 Thanks for visiting Pizza & Pet Paradise!")
                print("👋 Don't forget to like and subscribe for more AI fun!")
                break

            # Process the request
            response = app.invoke({"messages": [{"role": "user", "content": user_input}]}, config)

            # Get the response
            messages = response.get("messages", [])
            if messages:
                last_message = messages[-1]
                agent_name = getattr(last_message, "name", "Agent")
                content = getattr(last_message, "content", "No response")

                print(f"\n{agent_name}: {content}")
            else:
                print("\n❌ No response received")

        except KeyboardInterrupt:
            print("\n\n🍕🐕 Demo interrupted. Thanks for visiting Pizza & Pet Paradise!")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")

def show_demo_data():
    """Show current demo data state"""
    print("\n📊 PIZZA & PET PARADISE - CURRENT INVENTORY:")
    print(f"🍕 Pizzas: {len([p for p in demo_data['pizzas'] if p['available']])} available")
    for pizza in demo_data['pizzas']:
        status = "✅ Ready to cook!" if pizza['available'] else "❌ Sold out"
        print(f"  - {pizza['name']} ({pizza['price']}) - {status}")

    print(f"\n🐕 Pets: {len([p for p in demo_data['pets'] if p['available']])} looking for homes")
    for pet in demo_data['pets']:
        status = "💗 Ready for adoption" if pet['available'] else "🏠 Already adopted"
        print(f"  - {pet['name']} ({pet['type']}) - {status}")

    print(f"\n📋 Orders: {len(demo_data['orders'])}")
    for order in demo_data['orders']:
        print(f"  - {order['id']}: {order['customer']} → {order['pizza']} x {order['quantity']}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "console":
        # Run console version if specified
        print("\n🎥 STARTING PIZZA & PET PARADISE CONSOLE DEMO")
        run_console_demo()
    else:
        # Run Streamlit version by default
        main()