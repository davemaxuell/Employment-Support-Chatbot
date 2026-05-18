from .agent_planner import plan_execution

def analyze_query(query: str, history: str = ""):
    """
    Compatibility wrapper for older callers that expected a simple router result.
    The current system uses agent_planner.plan_execution for routing.
    """
    plan = plan_execution(query, history)
    routing = plan.get("routing", {})
    return {
        "need_retrieval": routing.get("use_rag", True),
        "collections": ["job_postings"] if routing.get("use_rag", True) else [],
        "k": 10,
    }
