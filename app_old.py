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
    /* Remove default padding */
    .main {
        padding: 2rem 1rem;
    }
    
    /* Typography */
    h1 {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        color: #111827;
    }
    
    h2 {
        font-size: 1.3rem;
        font-weight: 600;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        color: #1f2937;
    }
    
    h3 {
        font-size: 1rem;
        font-weight: 600;
        color: #374151;
    }
    
    /* Subtitle */
    .subtitle {
        font-size: 1rem;
        color: #6b7280;
        margin-bottom: 1.5rem;
        line-height: 1.5;
    }
    
    /* Container styling */
    .task-container {
        background-color: #f9fafb;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 1.25rem;
        margin: 0.75rem 0;
    }
    
    /* Task table styling */
    .task-table {
        width: 100%;
        border-collapse: collapse;
    }
    
    .task-table th {
        background-color: #f3f4f6;
        padding: 1rem;
        text-align: left;
        font-weight: 600;
        color: #374151;
        border-bottom: 2px solid #e5e7eb;
        font-size: 0.9rem;
    }
    
    .task-table td {
        padding: 1rem;
        border-bottom: 1px solid #e5e7eb;
        color: #111827;
    }
    
    .task-table tr:hover {
        background-color: #f9fafb;
    }
    
    /* Priority badges */
    .badge-high {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 0.25rem 0.75rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    
    .badge-medium {
        background-color: #fef3c7;
        color: #92400e;
        padding: 0.25rem 0.75rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    
    .badge-low {
        background-color: #d1fae5;
        color: #065f46;
        padding: 0.25rem 0.75rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    
    /* Status indicator */
    .status-online {
        display: inline-block;
        width: 8px;
        height: 8px;
        background-color: #10b981;
        border-radius: 50%;
        margin-right: 0.5rem;
    }
    
    .status-offline {
        display: inline-block;
        width: 8px;
        height: 8px;
        background-color: #ef4444;
        border-radius: 50%;
        margin-right: 0.5rem;
    }
    
    /* Summary box */
    .summary-box {
        background-color: #f0f9ff;
        border-left: 4px solid #0284c7;
        padding: 1.25rem;
        border-radius: 6px;
        line-height: 1.6;
        color: #1e40af;
    }
    
    /* Section divider */
    .section-divider {
        margin: 2rem 0;
        border: none;
        border-top: 1px solid #e5e7eb;
    }
    </style>
    """, unsafe_allow_html=True)

# ============================================================================
# CONFIGURATION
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
    """Analyze meeting and extract tasks using Ollama"""
    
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
        
        # Extract JSON from response
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1
        
        if json_start != -1 and json_end > json_start:
            json_str = response_text[json_start:json_end]
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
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
        return {"meeting_summary": f"Analysis failed: {str(e)}", "tasks": []}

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

*Created by Meeting to Action System*"""
        
        issue = repo.create_issue(
            title=f"[{priority[0]}] {task_title}",
            body=issue_body
        )
        
        return True, f"Issue created: {issue.html_url}"
    
    except Exception as e:
        return False, f"Error: {str(e)}"

def get_priority_badge(priority: str) -> str:
    """Return HTML badge for priority level"""
    priority_lower = priority.lower().strip()
    if priority_lower == "high":
        return '<span class="badge-high">High</span>'
    elif priority_lower == "medium":
        return '<span class="badge-medium">Medium</span>'
    else:
        return '<span class="badge-low">Low</span>'

# ============================================================================
# HEADER SECTION
# ============================================================================

st.markdown("""
    <div>
        <h1>Meeting to Action System</h1>
        <p class="subtitle">Transform meeting transcripts into structured engineering tasks</p>
    </div>
    <hr class="section-divider">
    """, unsafe_allow_html=True)

# ============================================================================
# SIDEBAR CONFIGURATION
# ============================================================================

with st.sidebar:
    st.markdown("### Configuration")
    st.markdown("---")
    
    github_enabled = st.checkbox(
        "Enable GitHub Integration",
        value=GITHUB_TOKEN is not None,
        help="Create GitHub issues directly from extracted tasks"
    )
    
    github_repo = ""
    if github_enabled:
        github_repo = st.text_input(
            "GitHub Repository",
            placeholder="owner/repository",
            help="Example: Deepthi1510/demo1"
        )
    
    st.markdown("---")
    st.markdown("### System Status")
    
    ollama_available = check_ollama_available()
    
    if ollama_available:
        status_html = '<span class="status-online"></span>'
        st.markdown(f"{status_html} **Ollama is running**", unsafe_allow_html=True)
    else:
        status_html = '<span class="status-offline"></span>'
        st.markdown(f"{status_html} **Ollama is offline**", unsafe_allow_html=True)
        st.warning("Start Ollama with: `ollama serve`")

# ============================================================================
# MAIN TABS
# ============================================================================

tab1, tab2, tab3 = st.tabs(["Input", "Analysis", "Export to GitHub"])

# ============================================================================
# TAB 1: INPUT
# ============================================================================

with tab1:
    st.markdown("### Meeting Transcript")
    st.markdown("Paste or type your meeting transcript, discussion notes, or conversation below.")
    
    with st.container():
        transcript = st.text_area(
            "Transcript input",
            height=350,
            placeholder="Enter your meeting transcript here...",
            label_visibility="collapsed"
        )
        
        st.session_state.transcript = transcript
        
        if transcript:
            word_count = len(transcript.split())
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Words", word_count)
            with col2:
                st.metric("Characters", len(transcript))
            with col3:
                st.metric("Lines", len(transcript.split('\n')))

# ============================================================================
# TAB 2: ANALYSIS
# ============================================================================

with tab2:
    st.markdown("### Analysis Results")
    st.markdown("Process your meeting transcript to extract actionable tasks and summary.")
    
    col1, col2 = st.columns([0.85, 0.15])
    
    with col1:
        if col2.button("Analyze", use_container_width=True, type="primary"):
            st.session_state.analyze_clicked = True
    
    st.markdown("---")
    
    # Handle analysis
    if st.session_state.get("analyze_clicked"):
        if not st.session_state.get("transcript"):
            st.warning("Please enter a meeting transcript first.")
        elif not ollama_available:
            st.error("Ollama is not running. Please start it before analyzing.")
        else:
            with st.spinner("Analyzing meeting transcript..."):
                preprocessed = preprocess_text(st.session_state.transcript)
                analysis = analyze_with_ollama(preprocessed)
                st.session_state.analysis = analysis
            
            st.success("Analysis complete.")
            st.session_state.analyze_clicked = False
    
    # Display results if available
    if "analysis" in st.session_state:
        analysis = st.session_state.analysis
        tasks = analysis.get("tasks", [])
        summary = analysis.get("meeting_summary", "")
        
        # Meeting Summary
        st.markdown("#### Meeting Summary")
        with st.container():
            st.markdown(
                f'<div class="summary-box">{summary}</div>',
                unsafe_allow_html=True
            )
        
        st.markdown("---")
        
        # Tasks Section
        st.markdown("#### Extracted Tasks")
        
        if not tasks:
            st.info("No tasks were extracted from the transcript.")
        else:
            # Metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Tasks", len(tasks))
            with col2:
                high_priority = sum(1 for t in tasks if t.get('priority', '').lower() == 'high')
                st.metric("High Priority", high_priority)
            with col3:
                teams = len(set(t.get('team', 'Unknown') for t in tasks))
                st.metric("Teams Involved", teams)
            
            st.markdown("---")
            
            # Tasks Table
            table_html = """
            <table class="task-table">
                <thead>
                    <tr>
                        <th style="width: 35%;">Task</th>
                        <th style="width: 35%;">Description</th>
                        <th style="width: 20%;">Priority</th>
                        <th style="width: 10%;">Team</th>
                    </tr>
                </thead>
                <tbody>
            """
            
            for task in tasks:
                title = task.get('task_title', 'Untitled')
                description = task.get('description', 'No description')
                priority = task.get('priority', 'Medium')
                team = task.get('team', 'Unknown')
                priority_badge = get_priority_badge(priority)
                
                table_html += f"""
                    <tr>
                        <td><strong>{title}</strong></td>
                        <td style="color: #6b7280; font-size: 0.9rem;">{description}</td>
                        <td>{priority_badge}</td>
                        <td><small>{team}</small></td>
                    </tr>
                """
            
            table_html += """
                </tbody>
            </table>
            """
            
            st.markdown(table_html, unsafe_allow_html=True)

# ============================================================================
# TAB 3: EXPORT TO GITHUB
# ============================================================================

with tab3:
    st.markdown("### Export Tasks to GitHub")
    st.markdown("Create GitHub issues from your extracted tasks.")
    
    st.markdown("---")
    
    if not ollama_available:
        st.error("Ollama is not running. Cannot proceed.")
    elif "analysis" not in st.session_state:
        st.info("Run analysis first to export tasks.")
    elif not github_enabled or not github_repo:
        st.warning("GitHub integration is not configured in the sidebar.")
    else:
        analysis = st.session_state.analysis
        tasks = analysis.get("tasks", [])
        summary = analysis.get("meeting_summary", "")
        
        if not tasks:
            st.info("No tasks available for export.")
        else:
            st.markdown(f"#### Exporting to `{github_repo}`")
            st.markdown(f"**{len(tasks)}** task(s) available for export")
            
            st.markdown("---")
            
            # Task selection
            st.markdown("##### Select Tasks to Export")
            
            tasks_to_export = []
            
            # Display tasks with checkboxes
            cols = st.columns([0.05, 0.35, 0.35, 0.15, 0.1])
            
            with cols[0]:
                st.markdown("**Select**")
            with cols[1]:
                st.markdown("**Task Title**")
            with cols[2]:
                st.markdown("**Description**")
            with cols[3]:
                st.markdown("**Priority**")
            with cols[4]:
                st.markdown("**Team**")
            
            st.markdown("---")
            
            for idx, task in enumerate(tasks):
                cols = st.columns([0.05, 0.35, 0.35, 0.15, 0.1])
                
                with cols[0]:
                    selected = st.checkbox(
                        f"task_{idx}",
                        value=True,
                        label_visibility="collapsed"
                    )
                    if selected:
                        tasks_to_export.append(task)
                
                with cols[1]:
                    st.markdown(f"**{task.get('task_title', f'Task {idx + 1}')}**")
                
                with cols[2]:
                    desc = task.get('description', '')
                    st.caption(desc[:50] + "..." if len(desc) > 50 else desc)
                
                with cols[3]:
                    priority = task.get('priority', 'Medium')
                    st.markdown(get_priority_badge(priority), unsafe_allow_html=True)
                
                with cols[4]:
                    st.caption(task.get('team', 'Unknown'))
            
            st.markdown("---")
            
            # Export button and stats
            col1, col2 = st.columns([0.75, 0.25])
            
            with col1:
                st.markdown(f"**{len(tasks_to_export)} task(s) selected**")
            
            with col2:
                export_btn = st.button(
                    "Create Issues",
                    type="primary",
                    use_container_width=True,
                    disabled=len(tasks_to_export) == 0
                )
            
            # Execute export
            if export_btn and tasks_to_export:
                st.markdown("---")
                st.markdown("##### Export Progress")
                
                progress_bar = st.progress(0)
                results_container = st.container()
                
                created = 0
                failed = 0
                results = []
                
                for idx, task in enumerate(tasks_to_export, 1):
                    success, msg = create_github_issue(
                        github_repo,
                        task.get('task_title', 'Task'),
                        task.get('description', ''),
                        summary,
                        task.get('priority', 'Medium')
                    )
                    
                    if success:
                        results.append(("Success", task.get('task_title')))
                        created += 1
                    else:
                        results.append(("Failed", task.get('task_title')))
                        failed += 1
                    
                    progress_bar.progress(idx / len(tasks_to_export))
                
                st.markdown("---")
                
                # Results summary
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Created", created)
                with col2:
                    st.metric("Failed", failed)
                with col3:
                    success_rate = (created / len(tasks_to_export) * 100) if tasks_to_export else 0
                    st.metric("Success Rate", f"{success_rate:.0f}%")
                
                if created > 0:
                    st.success(f"Successfully created {created} GitHub issue(s).")
                if failed > 0:
                    st.error(f"Failed to create {failed} issue(s).")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #9ca3af; font-size: 0.85rem;">Meeting to Action System • Powered by Ollama</p>',
    unsafe_allow_html=True
)
