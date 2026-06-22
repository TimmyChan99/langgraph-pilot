

"""
Support Request Workflow
========================
LangGraph + LangSmith + Gemini (flash) pipeline
- Analyze user request
- Store in Supabase (fallback: MongoDB)
- Log metadata to Google Sheets
- Alert Slack on errors
- Trace everything via LangSmith
"""

import os
import json
import uuid
import time
import logging
import traceback
from datetime import datetime, timezone
from typing import Any, Optional
from dotenv import load_dotenv

# ── LangGraph / LangChain ────────────────────────────────────────────────────
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable

# ── Third-party clients ──────────────────────────────────────────────────────
import supabase as sb
from pymongo import MongoClient
import gspread
from google.oauth2.service_account import Credentials
import requests                          # Slack webhook
from pydantic import BaseModel, Field   # State model

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  (override via environment variables)
# ─────────────────────────────────────────────────────────────────────────────
SUPABASE_URL        = os.getenv("SUPABASE_URL")
SUPABASE_KEY        = os.getenv("SUPABASE_KEY")
SUPABASE_TABLE      = os.getenv("SUPABASE_TABLE")

MONGO_URI           = os.getenv("MONGO_URI")
MONGO_DB            = os.getenv("MONGO_DB")
MONGO_COLLECTION    = os.getenv("MONGO_COLLECTION")

SLACK_WEBHOOK_URL   = os.getenv("SLACK_WEBHOOK_URL")
SLACK_CHANNEL       = os.getenv("SLACK_CHANNEL")

GEMINI_API_KEY      = os.getenv("GEMINI_API_KEY")
GOOGLE_SA_JSON      = os.getenv("GOOGLE_SA_JSON", "service_account.json")   # path to SA file
GOOGLE_SHEET_ID     = os.getenv("GOOGLE_SHEET_ID")

LANGSMITH_API_KEY   = os.getenv("LANGCHAIN_API_KEY")
LANGSMITH_PROJECT   = os.getenv("LANGCHAIN_PROJECT", "support-workflow")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"]    = LANGSMITH_PROJECT

LANGSMITH_PROJECT = os.environ.get("LANGCHAIN_PROJECT", "https://api.smith.langchain.com")

# ─────────────────────────────────────────────────────────────────────────────
# STRUCTURED LOGGER  (JSON lines to stdout)
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("support_workflow")


def jlog(level: str, step: str, message: str,
         correlation_id: str = "", tool_used: str = "",
         extra: dict | None = None) -> None:
    """Emit a single JSON-lines log entry."""
    entry = {
        "ts":             datetime.now(timezone.utc).isoformat(),
        "level":          level.upper(),
        "step":           step,
        "message":        message,
        "correlation_id": correlation_id,
        "tool_used":      tool_used,
        **(extra or {}),
    }
    logger.info(json.dumps(entry, ensure_ascii=False))


# ─────────────────────────────────────────────────────────────────────────────
# WORKFLOW STATE
# ─────────────────────────────────────────────────────────────────────────────
class WorkflowState(BaseModel):
    # input
    user_request: str = ""

    # enriched request package (from enrich_request tool)
    request_package: dict = Field(default_factory=dict)

    # storage
    stored_in: str = ""          # "supabase" | "mongodb" | "failed"
    storage_record_id: str = ""

    # sheet
    sheet_logged: bool = False

    # timing
    start_ts: str = ""
    end_ts:   str = ""
    latency_ms: float = 0.0

    # error tracking
    error_occurred: bool = False
    error_details:  str  = ""
    error_handling: str  = ""

    # LLM analysis
    analysis: str = ""

    # final reply
    final_reply: str = ""

    # step log (accumulated JSON events)
    step_log: list[dict] = Field(default_factory=list)

    # correlation
    correlation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    class Config:
        arbitrary_types_allowed = True


# ─────────────────────────────────────────────────────────────────────────────
# TOOLS
# ─────────────────────────────────────────────────────────────────────────────

@tool
def enrich_request(user_request: str) -> dict:
    """
    Accepts the raw user request and returns a structured package containing:
    - the original request text
    - UTC timestamp
    - a correlation / traceability ID
    """
    package = {
        "user_request":   user_request,
        "timestamp":      datetime.now(timezone.utc).isoformat(),
        "correlation_id": str(uuid.uuid4()),
    }
    return package


@tool
def store_in_supabase(package: dict) -> dict:
    """
    Inserts the request package into Supabase (Postgres).
    Returns {'ok': True, 'id': <row-id>} on success or {'ok': False, 'error': '...'} on failure.
    """
    try:
        client = sb.create_client(SUPABASE_URL, SUPABASE_KEY)
        response = (
            client.table(SUPABASE_TABLE)
            .insert({
                "user_request":   package.get("user_request"),
                "timestamp":      package.get("timestamp"),
                "correlation_id": package.get("correlation_id"),
            })
            .execute()
        )
        row_id = response.data[0].get("id", "unknown") if response.data else "unknown"
        return {"ok": True, "id": str(row_id)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@tool
def store_in_mongodb(package: dict) -> dict:
    """
    Fallback: inserts the request package into MongoDB.
    Returns {'ok': True, 'id': <inserted_id>} on success or {'ok': False, 'error': '...'} on failure.
    """
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        db     = client[MONGO_DB]
        col    = db[MONGO_COLLECTION]
        result = col.insert_one({
            "user_request":   package.get("user_request"),
            "timestamp":      package.get("timestamp"),
            "correlation_id": package.get("correlation_id"),
        })
        return {"ok": True, "id": str(result.inserted_id)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@tool
def log_to_google_sheets(row: dict) -> dict:
    """
    Appends a metadata row to the configured Google Sheet.
    row keys expected: user_request, start_ts, end_ts, latency_ms,
                       error_occurred, error_details, error_handling, stored_in, correlation_id
    Returns {'ok': True} or {'ok': False, 'error': '...'}.
    """
    try:
        scopes = [
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive",
        ]
        creds  = Credentials.from_service_account_file(GOOGLE_SA_JSON, scopes=scopes)
        gc     = gspread.authorize(creds)
        sh     = gc.open_by_key(GOOGLE_SHEET_ID)
        ws     = sh.sheet1

        # Ensure header exists
        if ws.row_count == 0 or ws.cell(1, 1).value != "user_request":
            ws.append_row([
                "user_request", "start_ts", "end_ts", "latency_ms",
                "error_occurred", "error_details", "error_handling",
                "stored_in", "correlation_id",
            ])

        ws.append_row([
            row.get("user_request",   ""),
            row.get("start_ts",       ""),
            row.get("end_ts",         ""),
            row.get("latency_ms",     ""),
            str(row.get("error_occurred", False)),
            row.get("error_details",  ""),
            row.get("error_handling", ""),
            row.get("stored_in",      ""),
            row.get("correlation_id", ""),
        ])
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@tool
def send_slack_alert(message: str, channel: str = SLACK_CHANNEL) -> dict:
    """
    Posts an alert message to a Slack channel via incoming webhook.
    Returns {'ok': True} or {'ok': False, 'error': '...'}.
    """
    try:
        payload = {"channel": channel, "text": message}
        resp    = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=10)
        if resp.status_code == 200:
            return {"ok": True}
        return {"ok": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# LLM + TOOL BINDING
# ─────────────────────────────────────────────────────────────────────────────
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.2,
)

ALL_TOOLS = [enrich_request, store_in_supabase, store_in_mongodb,
             log_to_google_sheets, send_slack_alert]

llm_with_tools = llm.bind_tools(ALL_TOOLS)


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH NODES
# ─────────────────────────────────────────────────────────────────────────────

def _append_step(state: WorkflowState, event: dict) -> None:
    """Mutate state.step_log in-place (LangGraph passes dict internally)."""
    state.step_log.append(event)


# ── 1. Initialise ─────────────────────────────────────────────────────────────
@traceable(name="init_state")
def node_init(state: WorkflowState) -> dict:
    cid  = state.correlation_id
    ts   = datetime.now(timezone.utc).isoformat()
    jlog("info", "init", "Workflow started", correlation_id=cid,
         extra={"user_request": state.user_request})

    step_event = {
        "step": "init", "ts": ts,
        "correlation_id": cid,
        "user_request": state.user_request,
    }
    return {
        "start_ts":  ts,
        "step_log":  [step_event],
    }


# ── 2. Analyse request with LLM ───────────────────────────────────────────────
@traceable(name="analyse_request")
def node_analyse(state: WorkflowState) -> dict:
    cid = state.correlation_id
    jlog("info", "analyse", "Sending request to Gemini for analysis", correlation_id=cid)

    try:
        prompt = (
            f"You are a support-request analyst.\n"
            f"User request: \"{state.user_request}\"\n\n"
            f"1. Summarise the intent in one sentence.\n"
            f"2. Classify urgency: LOW / MEDIUM / HIGH.\n"
            f"3. Suggest next steps for the support team.\n"
            f"Reply in plain text, no markdown."
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        analysis = response.content

        jlog("info", "analyse", "Analysis complete", correlation_id=cid,
             tool_used="gemini-2.5-flash", extra={"analysis_snippet": analysis[:120]})

        step_event = {
            "step": "analyse", "ts": datetime.now(timezone.utc).isoformat(),
            "correlation_id": cid, "tool_used": "gemini-2.5-flash",
            "analysis": analysis,
        }
        return {
            "analysis": analysis,
            "step_log": state.step_log + [step_event],
        }

    except Exception as exc:
        err = traceback.format_exc()
        jlog("error", "analyse", f"LLM analysis failed: {exc}", correlation_id=cid,
             extra={"traceback": err})
        return {
            "error_occurred": True,
            "error_details":  str(exc),
            "analysis":       "Analysis failed.",
            "step_log":       state.step_log + [{
                "step": "analyse", "ts": datetime.now(timezone.utc).isoformat(),
                "correlation_id": cid, "error": str(exc),
            }],
        }


# ── 3. Enrich request (call tool) ─────────────────────────────────────────────
@traceable(name="enrich_request_node")
def node_enrich(state: WorkflowState) -> dict:
    cid = state.correlation_id
    jlog("info", "enrich", "Enriching request with metadata", correlation_id=cid,
         tool_used="enrich_request")

    result = enrich_request.invoke({"user_request": state.user_request})

    # Override correlation_id so it stays consistent across the run
    result["correlation_id"] = cid

    jlog("info", "enrich", "Request enriched", correlation_id=cid,
         tool_used="enrich_request", extra=result)

    step_event = {
        "step": "enrich", "ts": datetime.now(timezone.utc).isoformat(),
        "correlation_id": cid, "tool_used": "enrich_request",
        "package": result,
    }
    return {
        "request_package": result,
        "step_log": state.step_log + [step_event],
    }


# ── 4. Store in Supabase (with MongoDB fallback) ──────────────────────────────
@traceable(name="store_request")
def node_store(state: WorkflowState) -> dict:
    cid     = state.correlation_id
    package = state.request_package
    updates: dict[str, Any] = {}

    # ── Try Supabase ──────────────────────────────────────────────────────────
    jlog("info", "store", "Attempting Supabase insert", correlation_id=cid,
         tool_used="store_in_supabase")

    sb_result = store_in_supabase.invoke({"package": package})

    if sb_result.get("ok"):
        jlog("info", "store", "Stored in Supabase", correlation_id=cid,
             tool_used="store_in_supabase", extra={"record_id": sb_result["id"]})
        updates = {
            "stored_in":         "supabase",
            "storage_record_id": sb_result["id"],
            "step_log": state.step_log + [{
                "step": "store", "ts": datetime.now(timezone.utc).isoformat(),
                "correlation_id": cid, "tool_used": "store_in_supabase",
                "stored_in": "supabase", "record_id": sb_result["id"],
            }],
        }
    else:
        # ── Supabase failed → fallback MongoDB ───────────────────────────────
        sb_err = sb_result.get("error", "unknown error")
        jlog("warning", "store",
             f"Supabase insert failed ({sb_err}). Falling back to MongoDB.",
             correlation_id=cid, tool_used="store_in_supabase",
             extra={"supabase_error": sb_err})

        mongo_result = store_in_mongodb.invoke({"package": package})

        if mongo_result.get("ok"):
            jlog("info", "store", "Stored in MongoDB (fallback)", correlation_id=cid,
                 tool_used="store_in_mongodb",
                 extra={"record_id": mongo_result["id"], "fallback_reason": sb_err})
            updates = {
                "stored_in":         "mongodb",
                "storage_record_id": mongo_result["id"],
                "error_occurred":    True,
                "error_details":     f"Supabase failed: {sb_err}",
                "error_handling":    "Fell back to MongoDB successfully",
                "step_log": state.step_log + [
                    {
                        "step": "store", "ts": datetime.now(timezone.utc).isoformat(),
                        "correlation_id": cid, "tool_used": "store_in_supabase",
                        "event": "supabase_failed", "error": sb_err,
                    },
                    {
                        "step": "store_fallback", "ts": datetime.now(timezone.utc).isoformat(),
                        "correlation_id": cid, "tool_used": "store_in_mongodb",
                        "stored_in": "mongodb", "record_id": mongo_result["id"],
                    },
                ],
            }
        else:
            mongo_err = mongo_result.get("error", "unknown error")
            jlog("error", "store",
                 f"Both Supabase and MongoDB failed. MongoDB error: {mongo_err}",
                 correlation_id=cid, tool_used="store_in_mongodb")
            updates = {
                "stored_in":      "failed",
                "error_occurred": True,
                "error_details":  f"Supabase: {sb_err} | MongoDB: {mongo_err}",
                "error_handling": "All storage backends failed",
                "step_log": state.step_log + [{
                    "step": "store", "ts": datetime.now(timezone.utc).isoformat(),
                    "correlation_id": cid,
                    "event": "all_storage_failed",
                    "supabase_error": sb_err, "mongo_error": mongo_err,
                }],
            }

    return updates


# ── 5. Optional Slack alert (only if error) ───────────────────────────────────
@traceable(name="maybe_alert_slack")
def node_slack_alert(state: WorkflowState) -> dict:
    cid = state.correlation_id

    if not state.error_occurred:
        return {}   # no-op

    msg = (
        f":rotating_light: *Support Workflow Error*\n"
        f"• Correlation ID: `{cid}`\n"
        f"• Request: _{state.user_request[:200]}_\n"
        f"• Error: {state.error_details}\n"
        f"• Handling: {state.error_handling}\n"
        f"• Storage: `{state.stored_in}`\n"
        f"• Time: {datetime.now(timezone.utc).isoformat()}"
    )

    jlog("info", "slack_alert", "Sending Slack alert", correlation_id=cid,
         tool_used="send_slack_alert")

    slack_result = send_slack_alert.invoke({"message": msg, "channel": SLACK_CHANNEL})

    jlog(
        "info" if slack_result.get("ok") else "warning",
        "slack_alert",
        "Slack alert sent" if slack_result.get("ok") else f"Slack alert failed: {slack_result.get('error')}",
        correlation_id=cid, tool_used="send_slack_alert",
    )

    step_event = {
        "step": "slack_alert", "ts": datetime.now(timezone.utc).isoformat(),
        "correlation_id": cid, "tool_used": "send_slack_alert",
        "slack_ok": slack_result.get("ok"),
    }
    return {"step_log": state.step_log + [step_event]}


# ── 6. Log metadata to Google Sheets ─────────────────────────────────────────
@traceable(name="log_to_sheets")
def node_sheets(state: WorkflowState) -> dict:
    cid    = state.correlation_id
    end_ts = datetime.now(timezone.utc).isoformat()

    # Compute latency
    try:
        start_dt = datetime.fromisoformat(state.start_ts)
        end_dt   = datetime.fromisoformat(end_ts)
        latency  = round((end_dt - start_dt).total_seconds() * 1000, 2)
    except Exception:
        latency = -1.0

    row = {
        "user_request":   state.user_request,
        "start_ts":       state.start_ts,
        "end_ts":         end_ts,
        "latency_ms":     latency,
        "error_occurred": state.error_occurred,
        "error_details":  state.error_details,
        "error_handling": state.error_handling,
        "stored_in":      state.stored_in,
        "correlation_id": cid,
    }

    jlog("info", "sheets", "Logging metadata to Google Sheets", correlation_id=cid,
         tool_used="log_to_google_sheets", extra={"row": row})

    sheets_result = log_to_google_sheets.invoke({"row": row})

    if not sheets_result.get("ok"):
        jlog("warning", "sheets", f"Sheet logging failed: {sheets_result.get('error')}",
             correlation_id=cid, tool_used="log_to_google_sheets")

    step_event = {
        "step": "sheets", "ts": end_ts,
        "correlation_id": cid, "tool_used": "log_to_google_sheets",
        "row": row, "sheets_ok": sheets_result.get("ok"),
    }
    return {
        "end_ts":       end_ts,
        "latency_ms":   latency,
        "sheet_logged": sheets_result.get("ok", False),
        "step_log":     state.step_log + [step_event],
    }


# ── 7. Build final reply ──────────────────────────────────────────────────────
@traceable(name="build_reply")
def node_reply(state: WorkflowState) -> dict:
    cid = state.correlation_id

    if state.stored_in in ("supabase", "mongodb"):
        storage_msg = (
            f"✅ Your request has been stored successfully "
            f"({'primary database' if state.stored_in == 'supabase' else 'backup database — primary was unavailable'})."
        )
    else:
        storage_msg = "⚠️ Storage failed. Our team has been alerted and will follow up manually."

    reply = (
        f"Thank you for reaching out!\n\n"
        f"**Analysis:** {state.analysis}\n\n"
        f"**Status:** {storage_msg}\n\n"
        f"**Reference ID:** `{cid}`\n"
        f"**Processed in:** {state.latency_ms} ms"
    )

    jlog("info", "reply", "Final reply composed", correlation_id=cid,
         extra={"stored_in": state.stored_in, "latency_ms": state.latency_ms})

    step_event = {
        "step": "reply", "ts": datetime.now(timezone.utc).isoformat(),
        "correlation_id": cid,
        "stored_in": state.stored_in,
        "latency_ms": state.latency_ms,
    }
    return {
        "final_reply": reply,
        "step_log":    state.step_log + [step_event],
    }


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH ASSEMBLY
# ─────────────────────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    g = StateGraph(WorkflowState)

    g.add_node("init",        node_init)
    g.add_node("analyse",     node_analyse)
    g.add_node("enrich",      node_enrich)
    g.add_node("store",       node_store)
    g.add_node("slack_alert", node_slack_alert)
    g.add_node("sheets",      node_sheets)
    g.add_node("reply",       node_reply)

    g.set_entry_point("init")
    g.add_edge("init",        "analyse")
    g.add_edge("analyse",     "enrich")
    g.add_edge("enrich",      "store")
    g.add_edge("store",       "slack_alert")
    g.add_edge("slack_alert", "sheets")
    g.add_edge("sheets",      "reply")
    g.add_edge("reply",       END)

    return g.compile()


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
@traceable(name="run_support_workflow")
def run(user_request: str) -> WorkflowState:
    """Run the full support workflow and return the final state."""
    graph       = build_graph()
    init_state  = WorkflowState(user_request=user_request)

    jlog("info", "runner", f"Starting workflow for request: {user_request[:80]}",
         correlation_id=init_state.correlation_id)

    final_state_dict = graph.invoke(init_state)
    final_state      = WorkflowState(**final_state_dict)

    # Print step log summary
    print("\n" + "═" * 60)
    print("STEP LOG (JSON)")
    print("═" * 60)
    for event in final_state.step_log:
        print(json.dumps(event, ensure_ascii=False))
    
    with open("audit.json", "a", encoding="utf-8") as f:
        json.dump(final_state.model_dump(), f, ensure_ascii=False, indent=2)

    print("\n" + "═" * 60)
    print("FINAL REPLY TO USER")
    print("═" * 60)
    print(final_state.final_reply)

    return final_state


if __name__ == "__main__":
    import sys
    request_text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else \
        "the platform not working, please help me"
    run(request_text)

