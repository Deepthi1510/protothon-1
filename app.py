"""
Meeting to Action System - Professional Application
Converts meeting transcripts into actionable tasks using Ollama
"""

import os
import json
from typing import Tuple, List, Dict

import streamlit as st
import ollama
from github import Github, GithubException
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Meeting to Action",
    page_icon="📋",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ============================================================================
# CUSTOM STYLING
# ============================================================================

st.markdown("""
    <style>
    /* Main container */
    .main {
        max-width: 900px;
        margin: 0 auto;
        padding: 2rem 1rem;
    }
    
    /* Typography */
    h1 {
        font-size: 1.8rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 0.5rem 0;
    }
    
    h2 {
        font-size: 1.2rem;
        font-weight: 600;
        color: #e0e0e0;
        margin: 1.5rem 0 1rem 0;
    }
    
    h3 {
        font-size: 0.95rem;
        font-weight: 600;
        color: #d0d0d0;
        margin: 1rem 0 0.5rem 0;
    }
    
    /* Subtitle */
    .subtitle {
        font-size: 0.95rem;
        color: #b0b0b0;
        margin-bottom: 2rem;
    }
    
    /* Summary box */
    .summary-box {
        background-color: #1a1a2e;
        border: 2px solid #00d4ff;
        border-left: 5px solid #00d4ff;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
        line-height: 1.6;
        color: #ffffff;
    }
    
    /* Task table */
    .task-table {
        width: 100%;
        border-collapse: collapse;
        margin: 1.5rem 0;
    }
    
    .task-table th {
        background-color: #2a2a3e;
        padding: 0.75rem 1rem;
        text-align: left;
        font-weight: 600;
        color: #ffffff;
        border-bottom: 2px solid #00d4ff;
        font-size: 0.85rem;
    }
    
    .task-table td {
        padding: 0.75rem 1rem;
        border-bottom: 1px solid #404040;
        color: #e0e0e0;
        font-size: 0.9rem;
    }
    
    .task-table tr:hover {
        background-color: #f9fafb;
    }
    
    /* Priority badges */
    .badge-high {
        background-color: #dc2626;
        color: #ffffff;
        padding: 0.25rem 0.75rem;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    .badge-medium {
        background-color: #d97706;
        color: #ffffff;
        padding: 0.25rem 0.75rem;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    .badge-low {
        background-color: #059669;
        color: #ffffff;
        padding: 0.25rem 0.75rem;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    /* Metrics */
    .metric-box {
        background-color: #1a1a2e;
        border: 2px solid #00d4ff;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #00d4ff;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #b0b0b0;
        margin-top: 0.5rem;
        font-weight: 500;
    }
    
    /* Button styling */
    .stButton > button {
        width: 100%;
        padding: 0.75rem 1rem;
        font-weight: 500;
        border-radius: 8px;
        border: none;
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================================================
# CORE FUNCTIONS
# ============================================================================

OLLAMA_MODEL = "phi"
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

def check_ollama_available():
    """Check if Ollama service is running"""
    try:
        ollama.list()
        return True
    except:
        return False

def preprocess_text(text: str) -> str:
    """Clean and preprocess text"""
    cleaned = " ".join(text.split())
    return cleaned

def analyze_with_ollama(transcript: str) -> Dict:
    """Analyze meeting and extract tasks"""
    
    # Step 1: Get meeting summary
    summary_prompt = f"""Summarize this meeting in 2-3 sentences:

{transcript}

Summary:"""
    
    try:
        summary_response = ollama.generate(
            model=OLLAMA_MODEL,
            prompt=summary_prompt,
            stream=False
        )
        meeting_summary = summary_response['response'].strip()
    except Exception as e:
        meeting_summary = f"Could not generate summary: {str(e)}"
    
    # Step 2: Extract tasks - use numbered list format which is more reliable
    tasks = []
    extract_prompt = f"""Your task is to extract action items from a meeting transcript.
List each action item as a numbered item. Be specific about what needs to be done.

Meeting transcript:
{transcript}

Action items needed:"""
    
    try:
        tasks_response = ollama.generate(
            model=OLLAMA_MODEL,
            prompt=extract_prompt,
            stream=False
        )
        tasks_text = tasks_response['response'].strip()
        
        # Parse numbered list or bullet list
        task_lines = []
        for line in tasks_text.split('\n'):
            line = line.strip()
            # Skip empty lines and headers
            if not line or line.lower().startswith('action') or line.lower().startswith('task') or '---' in line:
                continue
            
            # Remove numbering (1. 2. etc) and bullets (- *)
            cleaned_line = line
            if line and (line[0].isdigit() or line.startswith('-') or line.startswith('*')):
                # Remove leading number/bullet
                for i, char in enumerate(line):
                    if char.isalpha():
                        cleaned_line = line[i:].strip()
                        break
            
            if cleaned_line and len(cleaned_line) > 3:
                task_lines.append(cleaned_line)
        
        # Create task objects from extracted lines
        for task_title in task_lines:
            if task_title:
                # Try to infer priority from keywords
                priority = "Medium"
                priority_lower = task_title.lower()
                if any(word in priority_lower for word in ['urgent', 'asap', 'critical', 'high', 'important', 'immediately']):
                    priority = "High"
                elif any(word in priority_lower for word in ['soon', 'next', 'plan']):
                    priority = "Medium"
                elif any(word in priority_lower for word in ['later', 'optional', 'someday', 'low']):
                    priority = "Low"
                
                tasks.append({
                    "task_title": task_title[:100],  # Limit title length
                    "description": task_title,
                    "priority": priority,
                    "team": "Unknown"
                })
    
    except Exception as e:
        print(f"Error extracting tasks: {str(e)}")
        tasks = []
    
    return {
        "meeting_summary": meeting_summary,
        "tasks": tasks
    }

def create_github_issue(repo_name: str, task_title: str, description: str, 
                       summary: str, priority: str, assignees: List[str] = None) -> Tuple[bool, str]:
    """Create GitHub issue from task with optional assignees"""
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

*Created by Meeting to Action System*"""
        
        # Prepare assignees - convert to lowercase for GitHub usernames
        assignee_list = []
        if assignees:
            for assignee in assignees:
                if assignee and assignee.strip():
                    assignee_list.append(assignee.strip().lower())
        
        # Create issue without assignees first (as assignment might fail if user doesn't exist)
        issue = repo.create_issue(
            title=f"[{priority[0]}] {task_title}",
            body=issue_body
        )
        
        # Try to assign users if provided
        if assignee_list:
            try:
                issue.edit(assignees=assignee_list)
                issue_url = f"{issue.html_url}"
                assignee_text = f" (assigned to: {', '.join(assignee_list)})"
            except Exception as assign_error:
                # If assignment fails, still return success but note assignment failed
                issue_url = f"{issue.html_url}"
                assignee_text = f" (assignment failed: {str(assign_error)[:50]})"
            
            return True, f"Issue created: {issue_url}{assignee_text}"
        
        return True, f"Issue created: {issue.html_url}"
    
    except Exception as e:
        return False, f"Error: {str(e)}"

def get_priority_badge(priority: str) -> str:
    """Return HTML badge for priority"""
    priority_lower = priority.lower().strip()
    if priority_lower == "high":
        return '<span class="badge-high">High</span>'
    elif priority_lower == "medium":
        return '<span class="badge-medium">Medium</span>'
    else:
        return '<span class="badge-low">Low</span>'

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if "workflow_step" not in st.session_state:
    st.session_state.workflow_step = "input"

if "transcript" not in st.session_state:
    st.session_state.transcript = ""

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if "github_repo" not in st.session_state:
    st.session_state.github_repo = ""

if "github_enabled" not in st.session_state:
    st.session_state.github_enabled = GITHUB_TOKEN is not None

# ============================================================================
# HEADER
# ============================================================================

st.markdown("<h1>Meeting to Action</h1>", unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Transform meetings into structured action items</p>',
    unsafe_allow_html=True
)

# ============================================================================
# CONFIGURATION SECTION
# ============================================================================

with st.expander("⚙ Configuration", expanded=False):
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.github_enabled = st.checkbox(
            "Enable GitHub Integration",
            value=st.session_state.github_enabled,
            help="Create GitHub issues from tasks"
        )
    with col2:
        if st.session_state.github_enabled:
            st.session_state.github_repo = st.text_input(
                "Repository",
                value=st.session_state.github_repo,
                placeholder="owner/repository",
                help="Example: Deepthi1510/demo1"
            )

# Check Ollama status
ollama_available = check_ollama_available()

if not ollama_available:
    st.error("Ollama is not running. Start it with: `ollama serve`")
    st.stop()

st.markdown("---")

# ============================================================================
# WORKFLOW: STEP 1 - INPUT
# ============================================================================

if st.session_state.workflow_step == "input":
    st.markdown("<h2>Step 1: Enter Meeting Transcript</h2>", unsafe_allow_html=True)
    st.markdown("Paste your meeting notes, discussion points, or conversation below.")
    
    with st.container():
        transcript = st.text_area(
            "Meeting transcript",
            value=st.session_state.transcript,
            height=350,
            placeholder="Paste meeting transcript here...",
            label_visibility="collapsed"
        )
        
        st.session_state.transcript = transcript
        
        # Metrics
        if transcript:
            word_count = len(transcript.split())
            char_count = len(transcript)
            col1, col2 = st.columns(2)
            with col1:
                st.caption(f"Words: {word_count}")
            with col2:
                st.caption(f"Characters: {char_count}")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Analyze button
        col1, col2, col3 = st.columns([0.2, 0.6, 0.2])
        with col2:
            if st.button("Analyze Transcript", use_container_width=True, type="primary"):
                if not transcript.strip():
                    st.error("Please enter a transcript.")
                else:
                    st.session_state.workflow_step = "analyzing"
                    st.rerun()

# ============================================================================
# WORKFLOW: STEP 2 - ANALYZING
# ============================================================================

elif st.session_state.workflow_step == "analyzing":
    st.markdown("<h2>Analyzing Your Meeting</h2>", unsafe_allow_html=True)
    
    with st.spinner("Processing transcript with AI..."):
        preprocessed = preprocess_text(st.session_state.transcript)
        analysis = analyze_with_ollama(preprocessed)
        st.session_state.analysis = analysis
    
    # Auto-advance to results
    st.session_state.workflow_step = "results"
    st.rerun()

# ============================================================================
# WORKFLOW: STEP 3 - RESULTS
# ============================================================================

elif st.session_state.workflow_step == "results":
    if st.session_state.analysis is None:
        st.error("No analysis available. Please start over.")
        if st.button("Start Over"):
            st.session_state.workflow_step = "input"
            st.session_state.analysis = None
            st.rerun()
    else:
        analysis = st.session_state.analysis
        tasks = analysis.get("tasks", [])
        summary = analysis.get("meeting_summary", "")
        
        st.markdown("<h2>Analysis Results</h2>", unsafe_allow_html=True)
        
        # Meeting Summary
        st.markdown("#### Meeting Summary")
        st.markdown(
            f'<div class="summary-box">{summary}</div>',
            unsafe_allow_html=True
        )
        
        st.markdown("---")
        
        # Tasks metrics
        st.markdown("#### Extracted Tasks")
        
        if not tasks:
            st.info("No tasks were extracted from the transcript.")
            if st.button("Start Over"):
                st.session_state.workflow_step = "input"
                st.session_state.analysis = None
                st.rerun()
        else:
            # Show metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f'<div class="metric-box"><div class="metric-value">{len(tasks)}</div><div class="metric-label">Total Tasks</div></div>', 
                           unsafe_allow_html=True)
            with col2:
                high_count = sum(1 for t in tasks if t.get('priority', '').lower() == 'high')
                st.markdown(f'<div class="metric-box"><div class="metric-value">{high_count}</div><div class="metric-label">High Priority</div></div>', 
                           unsafe_allow_html=True)
            with col3:
                teams_set = set(t.get('team', 'Unknown') for t in tasks)
                st.markdown(f'<div class="metric-box"><div class="metric-value">{len(teams_set)}</div><div class="metric-label">Teams</div></div>', 
                           unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Tasks display using dataframe
            task_data = []
            for task in tasks:
                task_data.append({
                    "Task": task.get('task_title', 'Untitled'),
                    "Description": task.get('description', 'No description'),
                    "Priority": task.get('priority', 'Medium'),
                    "Team": task.get('team', 'Unknown')
                })
            
            if task_data:
                import pandas as pd
                df = pd.DataFrame(task_data)
                st.dataframe(df, use_container_width=True, hide_index=True)
            
            st.markdown("---")
            
            # Action buttons
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("Start Over", use_container_width=True):
                    st.session_state.workflow_step = "input"
                    st.session_state.transcript = ""
                    st.session_state.analysis = None
                    st.rerun()
            
            with col3:
                if st.session_state.github_enabled and st.session_state.github_repo:
                    if st.button("Export to GitHub", use_container_width=True, type="primary"):
                        st.session_state.workflow_step = "export"
                        st.rerun()
                else:
                    st.button("Export to GitHub", use_container_width=True, disabled=True)

# ============================================================================
# WORKFLOW: STEP 4 - EXPORT
# ============================================================================

elif st.session_state.workflow_step == "export":
    if st.session_state.analysis is None:
        st.error("No analysis available.")
        st.rerun()
    else:
        analysis = st.session_state.analysis
        tasks = analysis.get("tasks", [])
        summary = analysis.get("meeting_summary", "")
        
        # Show summary info
        st.markdown("<h2>Export to GitHub</h2>", unsafe_allow_html=True)
        st.markdown(f"Creating issues in: **{st.session_state.github_repo}**")
        
        st.markdown("---")
        
        # Task selection
        st.markdown("#### Select Tasks to Export")
        
        # Initialize if needed
        if "tasks_to_export" not in st.session_state:
            st.session_state.tasks_to_export = {i: True for i in range(len(tasks))}
        
        # Display tasks with checkboxes
        cols = st.columns([0.05, 0.25, 0.25, 0.15, 0.15, 0.15])
        with cols[0]:
            st.markdown("**✓**")
        with cols[1]:
            st.markdown("**Task**")
        with cols[2]:
            st.markdown("**Description**")
        with cols[3]:
            st.markdown("**Priority**")
        with cols[4]:
            st.markdown("**Team**")
        with cols[5]:
            st.markdown("**Assignees**")
        
        st.markdown("---")
        
        # Initialize assignees storage if needed
        if "task_assignees" not in st.session_state:
            st.session_state.task_assignees = {i: "" for i in range(len(tasks))}
        
        for idx, task in enumerate(tasks):
            cols = st.columns([0.05, 0.25, 0.25, 0.15, 0.15, 0.15])
            
            with cols[0]:
                st.session_state.tasks_to_export[idx] = st.checkbox(
                    f"task_{idx}",
                    value=st.session_state.tasks_to_export.get(idx, True),
                    label_visibility="collapsed"
                )
            
            with cols[1]:
                st.markdown(f"**{task.get('task_title', f'Task {idx + 1}')}**")
            
            with cols[2]:
                desc = task.get('description', '')
                st.caption(desc[:30] + "..." if len(desc) > 30 else desc)
            
            with cols[3]:
                st.markdown(get_priority_badge(task.get('priority', 'Medium')), 
                           unsafe_allow_html=True)
            
            with cols[4]:
                st.caption(task.get('team', 'Unknown'))
            
            with cols[5]:
                st.session_state.task_assignees[idx] = st.text_input(
                    f"Assignees for task {idx}",
                    value=st.session_state.task_assignees.get(idx, ""),
                    placeholder="username1, username2",
                    label_visibility="collapsed",
                    key=f"assignee_{idx}"
                )
        
        st.markdown("---")
        
        # Count selected
        selected_count = sum(1 for v in st.session_state.tasks_to_export.values() if v)
        st.markdown(f"**{selected_count} task(s) selected**")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Export buttons
        col1, col2, col3 = st.columns([0.2, 0.3, 0.3])
        
        with col1:
            if st.button("Cancel", use_container_width=True):
                st.session_state.workflow_step = "results"
                st.rerun()
        
        with col3:
            if st.button("Create Issues", use_container_width=True, type="primary", 
                        disabled=selected_count == 0):
                # Execute exports
                st.markdown("---")
                st.markdown("#### Creating Issues...")
                
                progress_bar = st.progress(0)
                
                created = 0
                failed = 0
                
                tasks_to_create = [tasks[i] for i in range(len(tasks)) 
                                  if st.session_state.tasks_to_export.get(i, False)]
                
                for idx, task in enumerate(tasks_to_create, 1):
                    # Get assignees for this task
                    task_idx = next((i for i, t in enumerate(tasks) if t == task), 0)
                    assignee_str = st.session_state.task_assignees.get(task_idx, "")
                    assignees = [a.strip() for a in assignee_str.split(",") if a.strip()] if assignee_str else []
                    
                    success, msg = create_github_issue(
                        st.session_state.github_repo,
                        task.get('task_title', 'Task'),
                        task.get('description', ''),
                        summary,
                        task.get('priority', 'Medium'),
                        assignees=assignees
                    )
                    
                    if success:
                        created += 1
                        task_name = task.get('task_title', 'Task')
                        if assignees:
                            st.success(f"✓ {task_name} → {', '.join(assignees)}")
                        else:
                            st.success(f"✓ {task_name}")
                    else:
                        failed += 1
                        st.error(f"✗ {task.get('task_title')}")
                    
                    progress_bar.progress(idx / len(tasks_to_create))
                
                st.markdown("---")
                
                # Results
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f'<div class="metric-box"><div class="metric-value">{created}</div><div class="metric-label">Created</div></div>', 
                               unsafe_allow_html=True)
                with col2:
                    st.markdown(f'<div class="metric-box"><div class="metric-value">{failed}</div><div class="metric-label">Failed</div></div>', 
                               unsafe_allow_html=True)
                with col3:
                    success_rate = (created / len(tasks_to_create) * 100) if tasks_to_create else 0
                    st.markdown(f'<div class="metric-box"><div class="metric-value">{success_rate:.0f}%</div><div class="metric-label">Success</div></div>', 
                               unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Completion message
                st.success("Issue creation complete!")
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                if st.button("Start Over", use_container_width=True):
                    st.session_state.workflow_step = "input"
                    st.session_state.transcript = ""
                    st.session_state.analysis = None
                    st.session_state.tasks_to_export = {}
                    st.session_state.task_assignees = {}
                    st.rerun()

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #9ca3af; font-size: 0.85rem;">Meeting to Action • Powered by Ollama</p>',
    unsafe_allow_html=True
)
