
import asyncio
import json
import logging
from ag_ui_adk.adk_agent import ADKAgent, RunAgentInput
from ag_ui_adk.session_manager import SessionManager
from google.adk.agents import BaseAgent
from google.adk.models import Model
from google.adk.types import Message

# Setup logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Mock Agent
class MockAgent(BaseAgent):
    def __init__(self, name="mock_agent"):
        super().__init__(name=name, model=Model(name="mock-model"))
        self.tools = []

async def verify_persistence():
    # Initialize SessionManager
    session_manager = SessionManager()
    
    # Initialize ADKAgent
    agent = ADKAgent(
        adk_agent=MockAgent(),
        session_manager=session_manager
    )
    
    thread_id = "test_thread_persistence"
    app_name = "test_app"
    user_id = "test_user"
    
    # 1. First Request: Simulate initial state
    initial_state = {"custom_var": "initial_value"}
    input1 = RunAgentInput(
        thread_id=thread_id,
        run_id="run1",
        messages=[Message(content="Hello", role="user")],
        state=initial_state,
        tools=[]
    )
    
    print("\n--- Starting Run 1 ---")
    # We need to run this in a way that simulates the endpoint
    # But for now, let's just call _ensure_session_exists and update_session_state directly
    # as _run_adk_in_background does.
    
    await agent._ensure_session_exists(app_name, user_id, thread_id, initial_state)
    await session_manager.update_session_state(thread_id, app_name, user_id, initial_state)
    
    # Verify state in session
    session1 = await session_manager.get_session_state(thread_id, app_name, user_id)
    print(f"Session State after Run 1 init: {json.dumps(session1, default=str)}")
    
    # Simulate agent stack change (e.g. routing to subagent)
    # We'll manually update the state to simulate what the ADK would do
    new_stack = ["root_agent", "sub_agent"]
    update_event = {"agent_stack": new_stack, "custom_var": "updated_value"}
    await session_manager.update_session_state(thread_id, app_name, user_id, update_event)
    
    session1_updated = await session_manager.get_session_state(thread_id, app_name, user_id)
    print(f"Session State after update: {json.dumps(session1_updated, default=str)}")
    
    if session1_updated.get("agent_stack") != new_stack:
        print("❌ FAILED: Agent stack not updated in session 1")
        return

    # 2. Second Request: Simulate sending back the state
    # The frontend sends back the state it received.
    # Let's assume the frontend received session1_updated.
    
    input2_state = session1_updated
    
    print("\n--- Starting Run 2 ---")
    # Now we start a new run, passing the state back
    
    # Simulate what _run_adk_in_background does
    await agent._ensure_session_exists(app_name, user_id, thread_id, input2_state)
    await session_manager.update_session_state(thread_id, app_name, user_id, input2_state)
    
    # Verify state in session
    session2 = await session_manager.get_session_state(thread_id, app_name, user_id)
    print(f"Session State after Run 2 init: {json.dumps(session2, default=str)}")
    
    if session2.get("agent_stack") == new_stack:
        print("✅ SUCCESS: Agent stack persisted in Run 2")
    else:
        print(f"❌ FAILED: Agent stack lost in Run 2. Expected {new_stack}, got {session2.get('agent_stack')}")

if __name__ == "__main__":
    asyncio.run(verify_persistence())
