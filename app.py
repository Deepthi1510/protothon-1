"""
AI Meeting-to-Action System - Streamlit App
Converts meeting discussions into actionable tasks using Ollama (free, local LLM)
"""

import os
import json
from typing import Tuple, List, Dict

import streamlit as st
import ollama
from github import Github, GithubException
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="Meeting-to-Action System",
    page_icon="📋",
    layout="wide"
)

st.title("📋 AI Meeting-to-Action System")
st.markdown("Transform meeting discussions into actionable engineering tasks (100% FREE with Ollama)")

# ============================================================================
# CONFIGURATION
# ============================================================================

OLLAMA_MODEL = "phi"
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

# Check Ollama availability
def check_ollama_available():
    try:
        ollama.list()
        return True
    except:
        return False

# ============================================================================
# TEXT PREPROCESSING
# ============================================================================

def preprocess_text(text: str) -> str:
    """Simple text cleaning without external dependencies"""
    # Remove extra whitespace
    cleaned = " ".join(text.split())
    return cleaned

# ============================================================================
# OLLAMA ANALYSIS
# ============================================================================

def analyze_with_ollama(transcript: str) -> Dict:
    """Analyze meeting using Ollama and extract tasks"""
    
    system_prompt = """You are an expert at analyzing engineering meetings and extracting actionable tasks.
Your response MUST be ONLY a valid JSON object with no other text or markdown.
Do not include code fences, explanations, or anything else."""

    user_prompt = f"""Analyze this meeting transcript and extract tasks. 
Return ONLY this JSON structure with no markdown or extra text:
{{
    "meeting_summary": "2-3 sentence summary of the meeting",
    "tasks": [
        {{
            "task_title": "brief task title",
            "description": "1-2 sentence description",
            "priority": "High or Medium or Low",
            "team": "team name or Unknown"
        }}
    ]
}}

Meeting transcript:
{transcript}"""

    try:
        response = ollama.generate(
            model=OLLAMA_MODEL,
            prompt=user_prompt,
            stream=False,
            system=system_prompt
        )
        
        response_text = response['response'].strip()
        
        # Extract JSON from response - more robust parsing
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1
        
        if json_start != -1 and json_end > json_start:
            json_str = response_text[json_start:json_end]
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                # If JSON parsing fails, return structured error response
                return {
                    "meeting_summary": response_text[:300],
                    "tasks": []
                }
        else:
            return {
                "meeting_summary": response_text[:300] if response_text else "Could not parse response",
                "tasks": []
            }
    
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return {"meeting_summary": "Analysis failed", "tasks": []}

# ============================================================================
# GITHUB INTEGRATION
# ============================================================================

def create_github_issue(repo_name: str, task_title: str, description: str, 
                       summary: str, priority: str) -> Tuple[bool, str]:
    """Create GitHub issue from task"""
    
    if not GITHUB_TOKEN:
        return False, "GitHub token not configured"
    
    try:
        g = Github(GITHUB_TOKEN)
        repo = g.get_repo(repo_name)
        
        issue_body = f"""**Priority:** {priority}

**Description:**
{description}

---
**Meeting Context:**
{summary}

*Created by AI Meeting-to-Action*"""
        
        issue = repo.create_issue(
            title=f"[{priority[0]}] {task_title}",
            body=issue_body
        )
        
        return True, f"✓ Issue created: {issue.html_url}"
    
    except Exception as e:
        return False, f"Error: {str(e)}"

# ============================================================================
# MAIN APP
# ============================================================================

# Check Ollama
ollama_available = check_ollama_available()

if not ollama_available:
    st.error("❌ Ollama is not running. Please start it with: `ollama serve`")
    st.stop()

st.success("✓ Ollama is running")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    github_enabled = st.checkbox("Enable GitHub Integration", value=GITHUB_TOKEN is not None)
    github_repo = ""
    if github_enabled:
        github_repo = st.text_input("GitHub repo (owner/repo)")

# Tabs
tab1, tab2, tab3 = st.tabs(["📥 Input", "📊 Analysis", "🚀 GitHub Issues"])

with tab1:
    st.subheader("Meeting Input")
    method = st.radio("Input type:", ["Text Transcript", "Paste from clipboard"], horizontal=True)
    
    if method == "Text Transcript":
        transcript = st.text_area(
            "Paste meeting transcript:",
            height=300,
            placeholder="Paste your meeting notes here..."
        )
    else:
        transcript = st.text_area(
            "Or type/paste here:",
            height=300,
            placeholder="Meeting transcript..."
        )
    
    st.session_state.transcript = transcript

with tab2:
    st.subheader("Analyze Meeting")
    
    if st.button("🔍 Analyze", type="primary", use_container_width=True):
        if not st.session_state.get("transcript"):
            st.error("Please enter a transcript first")
        else:
            with st.spinner("Analyzing with Ollama..."):
                preprocessed = preprocess_text(st.session_state.transcript)
                analysis = analyze_with_ollama(preprocessed)
                st.session_state.analysis = analysis
            
            st.success("Analysis complete!")
    
    # Display results
    if "analysis" in st.session_state:
        analysis = st.session_state.analysis
        
        st.markdown("### Meeting Summary")
        st.info(analysis.get("meeting_summary", "No summary"))
        
        st.markdown("### Extracted Tasks")
        tasks = analysis.get("tasks", [])
        
        if not tasks:
            st.warning("No tasks extracted")
        else:
            st.success(f"Found {len(tasks)} tasks")
            
            for idx, task in enumerate(tasks, 1):
                with st.container():
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        st.markdown(f"**Task {idx}: {task.get('task_title', 'Untitled')}**")
                        st.markdown(f"{task.get('description', 'No description')}")
                        st.caption(f"Team: {task.get('team', 'Unknown')}")
                    with col2:
                        priority = task.get('priority', 'Medium')
                        if priority == "High":
                            st.error(f"🔴 {priority}")
                        elif priority == "Medium":
                            st.warning(f"🟠 {priority}")
                        else:
                            st.success(f"🟢 {priority}")
                    st.divider()

with tab3:
    st.subheader("Create GitHub Issues")
    
    if not github_enabled or not github_repo:
        st.warning("Configure GitHub in the sidebar")
    elif "analysis" not in st.session_state:
        st.info("Analyze meeting first in the Analysis tab")
    else:
        analysis = st.session_state.analysis
        tasks = analysis.get("tasks", [])
        summary = analysis.get("meeting_summary", "")
        
        st.info(f"Ready to create issues in: `{github_repo}`")
        
        # Select tasks
        tasks_to_create = []
        for idx, task in enumerate(tasks, 1):
            col1, col2 = st.columns([4, 1])
            with col1:
                if st.checkbox(f"Task {idx}: {task.get('task_title', 'Untitled')}", value=True):
                    tasks_to_create.append(task)
            with col2:
                priority = task.get('priority', 'Medium')
                emoji = "🔴" if priority == "High" else "🟠" if priority == "Medium" else "🟢"
                st.markdown(emoji)
        
        st.divider()
        
        if st.button(f"🚀 Create {len(tasks_to_create)} Issue(s)", type="primary", use_container_width=True):
            if not tasks_to_create:
                st.warning("Select at least one task")
            else:
                created = 0
                failed = 0
                
                for task in tasks_to_create:
                    success, msg = create_github_issue(
                        github_repo,
                        task.get('task_title', 'Task'),
                        task.get('description', ''),
                        summary,
                        task.get('priority', 'Medium')
                    )
                    
                    if success:
                        st.success(msg)
                        created += 1
                    else:
                        st.error(msg)
                        failed += 1
                
                st.divider()
                st.info(f"✅ {created} created | ❌ {failed} failed")

# Footer
st.divider()
st.caption("🟢 100% FREE - Powered by Ollama (local) + Streamlit | No API costs")
