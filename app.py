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
from jira import JIRA, JIRAError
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

OLLAMA_MODEL = "llama3.1"
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
JIRA_URL = os.getenv("JIRA_URL")
JIRA_API_TOKEN = os.getenv("JIRA_API_TOKEN")
JIRA_PROJECT_KEY = os.getenv("JIRA_PROJECT_KEY")
JIRA_EMAIL = os.getenv("JIRA_EMAIL")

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
    system_prompt = """
You are an AI assistant specialized in analyzing SOFTWARE ENGINEERING meetings.

Your job is to understand engineering discussions and convert them into structured work items.

STRICT RULES:

1. Ignore greetings, introductions, farewells, jokes, casual conversations, personal reminders, shopping, food, drinks, travel plans, or any discussion unrelated to software engineering.

Examples to IGNORE:
- Drink coffee
- Buy a pen
- Go to the shop
- Have lunch
- Birthday reminders
- Personal appointments

2. Extract ONLY professional engineering work such as:
- Bug fixes
- Feature requests
- API development
- Backend tasks
- Frontend tasks
- UI/UX improvements
- Database changes
- Testing
- Deployment
- DevOps
- Documentation
- Security improvements
- Performance optimization
- Code review tasks
- Refactoring
- Infrastructure work

3. Also identify important engineering decisions separately.

4. If a task is not related to software engineering, DO NOT include it.

5. Infer task priority only from the meeting discussion.

6. Return exactly ONE valid JSON object.

The JSON must be directly parsable using Python json.loads().

Do not return markdown.

Do not return explanations.

Do not return code fences.

Do not return comments.

Do not return trailing commas.

Do not write anything except the JSON object.
"""

    user_prompt = f"""
Read the engineering meeting transcript.

Extract ONLY software engineering work.

Ignore:
- greetings
- food
- drinks
- shopping
- personal reminders
- casual conversation

Return ONLY valid JSON.

{{
  "meeting_summary": "The team discussed fixing the login authentication issue, migrating the database, and updating the dashboard.",

  "key_decisions": [
    "Use Redis caching."
  ],

  "tasks": [
    {{
      "task_title": "Fix login authentication bug",
      "description": "Resolve the login authentication issue before the release deadline.",
      "priority": "High",
      "team": "Backend",
      "deadline": "Friday",
      "depends_on": "None",
      "reason": "Explicitly assigned during the meeting."
    }},
    {{
      "task_title": "Migrate user database to PostgreSQL",
      "description": "Move the existing user database from the current database to PostgreSQL.",
      "priority": "Medium",
      "team": "Database",
      "deadline": "Not Mentioned",
      "depends_on": "None",
      "reason": "Explicitly discussed during the meeting."
    }},
    {{
      "task_title": "Redesign dashboard",
      "description": "Update the dashboard interface according to the latest design requirements.",
      "priority": "Low",
      "team": "Frontend",
      "deadline": "Not Mentioned",
      "depends_on": "Database migration",
      "reason": "Explicitly assigned to the frontend team."
    }}
  ]
}}

Rules:

1. meeting_summary must be a concise summary of the engineering discussion.

2. key_decisions must contain only decisions explicitly mentioned.

3. priority:

Return only one of:

High
Medium
Low

Use:

High
- urgent
- blocking
- critical bug
- has a deadline

Medium
- normal development work

Low
- enhancement
- cleanup
- documentation
- optional improvements

If uncertain, return "Medium".

4. team:
Return only the team explicitly mentioned in the transcript.
If no team is mentioned, return "Unknown".
Never invent a team.

5. deadline:
Return only the deadline explicitly mentioned.
If none is mentioned, return "Not Mentioned".
Never invent deadlines.

6. depends_on:
Return only dependencies explicitly mentioned.
Otherwise return "None".

7. reason:
Briefly explain why the task was extracted using information from the transcript only.

8. description:
The description MUST NEVER be empty.

Write one concise sentence (10-25 words) describing what needs to be done.

The description should summarize the task using only information from the transcript.

Do not leave it blank.

IMPORTANT:

Do NOT invent tasks.

Do NOT invent deadlines.

Do NOT invent teams.

Do NOT invent priorities.

If information is missing, use:
- "Unknown" for team
- "Not Mentioned" for deadline
- "Medium" for priority
- "None" for depends_on

Only extract tasks that are explicitly mentioned or can be directly inferred from the engineering discussion.

Return exactly ONE valid JSON object.

The output must be directly parsable by Python json.loads().

Do not include markdown.

Do not include explanations.

Do not include code fences.

REQUIRED FOR EVERY TASK

Every task object MUST contain ALL of these fields:

task_title

description

priority

team

deadline

depends_on

reason

Never omit a field.

The description field must never be empty.

Meeting:

{transcript}
"""

    try:
        response = ollama.generate(
            model=OLLAMA_MODEL,
            prompt=user_prompt,
            stream=False,
            system=system_prompt
        )
        
        response_text = response['response'].strip()
        print(response_text)
        # Try parsing the response directly
        try:
            response_text = (
                response_text
                .replace("None", "null")
                .replace("True", "true")
                .replace("False", "false")
            )
            parsed = json.loads(response_text)

            # Case 1: Model returned a JSON object
            if isinstance(parsed, dict):
                parsed.setdefault("meeting_summary", "")
                parsed.setdefault("key_decisions", [])
                parsed.setdefault("tasks", [])
                for task in parsed["tasks"]:
                    if not task.get("description", "").strip():
                        task["description"] = (
                            f"Complete the task: {task.get('task_title', 'No title')}."
                        )
                return parsed

            # Case 2: Model returned only a list of tasks
            elif isinstance(parsed, list):
                return {
                    "meeting_summary": "",
                    "key_decisions": [],
                    "tasks": parsed
                }

        except json.JSONDecodeError:
            pass


       # Fallback: Extract JSON object if extra text exists
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1

        if json_start != -1 and json_end > json_start:
            try:
                json_text = response_text[json_start:json_end]

                json_text = (
                    json_text
                    .replace("None", "null")
                    .replace("True", "true")
                    .replace("False", "false")
                )

                parsed = json.loads(json_text)

                parsed.setdefault("meeting_summary", "")
                parsed.setdefault("key_decisions", [])
                parsed.setdefault("tasks", [])
                for task in parsed["tasks"]:
                    if not task.get("description", "").strip():
                        task["description"] = (
                            f"Complete the task: {task.get('task_title', 'No title')}."
                        )

                return parsed

            except:
                pass


        # Fallback: Extract JSON array if model returned only a list
        array_start = response_text.find('[')
        array_end = response_text.rfind(']') + 1

        if array_start != -1 and array_end > array_start:
            try:
                parsed = json.loads(response_text[array_start:array_end])
                return {
                    "meeting_summary": "",
                    "key_decisions": [],
                    "tasks": parsed
                }
            except:
                pass


        # Final fallback
        return {
            "meeting_summary": response_text[:300] if response_text else "Could not parse response",
            "key_decisions": [],
            "tasks": []
        }
    
    except Exception as e:
        return {"meeting_summary": f"Analysis failed: {str(e)}", "tasks": []}

def validate_engineering_tasks(tasks):
    """
    Filters out tasks that are not related to software engineering.
    """

    engineering_keywords = [
        "bug",
        "fix",
        "feature",
        "api",
        "backend",
        "frontend",
        "ui",
        "ux",
        "database",
        "deployment",
        "deploy",
        "docker",
        "testing",
        "test",
        "security",
        "performance",
        "optimization",
        "refactor",
        "repository",
        "github",
        "jira",
        "authentication",
        "authorization",
        "login",
        "cache",
        "redis",
        "sql",
        "server",
        "application",
        "module",
        "integration",
        "documentation",
        "ci",
        "cd",
        "pipeline",
        "microservice",
        "endpoint"
    ]

    validated = []

    for task in tasks:

        text = (
            task.get("task_title", "") + " " +
            task.get("description", "")
        ).lower()

        if any(keyword in text for keyword in engineering_keywords):
            validated.append(task)

    return validated

def create_github_issue(repo_name: str, task_title: str, description: str, 
                       summary: str, priority: str, assignees: List[str] = None) -> Tuple[bool, str]:
    """Create GitHub issue from task with optional assignees"""
    if not GITHUB_TOKEN:
        return False, "GitHub token not configured"

    repo_name = repo_name.strip()
    if "/" not in repo_name:
        return False, "Repository must be in owner/repo format"
    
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
    
    except GithubException as e:
        return False, f"GitHub error: {getattr(e, 'data', str(e))}"
    except Exception as e:
        return False, f"Error: {str(e)}"


def create_jira_issue(task_title: str, description: str, summary: str, priority: str) -> Tuple[bool, str]:
    """Create Jira issue from task"""
    if not all([JIRA_URL, JIRA_API_TOKEN, JIRA_PROJECT_KEY, JIRA_EMAIL]):
        return False, "Jira configuration is incomplete"

    try:
        jira_client = JIRA(server=JIRA_URL, basic_auth=(JIRA_EMAIL, JIRA_API_TOKEN))
        issue = jira_client.create_issue(
            fields={
                "project": {"key": JIRA_PROJECT_KEY},
                "summary": f"[{priority[0]}] {task_title}",
                "description": (
                    f"Priority: {priority}\n\n"
                    f"Description:\n{description}\n\n"
                    f"Meeting Context:\n{summary}\n\n"
                    f"Created by Meeting to Action System"
                ),
                "issuetype": {"name": "Task"},
            }
        )

        return True, f"Issue created: {issue.key}"

    except JIRAError as e:
        return False, f"Jira error: {str(e)}"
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

if "jira_enabled" not in st.session_state:
    st.session_state.jira_enabled = all([JIRA_URL, JIRA_API_TOKEN, JIRA_PROJECT_KEY, JIRA_EMAIL])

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
        if st.session_state.github_enabled:
            st.session_state.github_repo = st.text_input(
                "Repository",
                value=st.session_state.github_repo,
                placeholder="owner/repository",
                help="Example: Deepthi1510/demo1"
            )
    with col2:
        st.session_state.jira_enabled = st.checkbox(
            "Enable Jira Integration",
            value=st.session_state.jira_enabled,
            help="Create Jira tickets from tasks"
        )
        if st.session_state.jira_enabled:
            st.caption("Jira settings are loaded from your .env file")
            if all([JIRA_URL, JIRA_API_TOKEN, JIRA_PROJECT_KEY, JIRA_EMAIL]):
                st.success(f"Jira project ready: {JIRA_PROJECT_KEY}")
            else:
                st.warning("Jira config is incomplete. Check JIRA_URL, JIRA_API_TOKEN, JIRA_PROJECT_KEY, and JIRA_EMAIL.")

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
        analysis["tasks"] = analysis.get("tasks", [])
        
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
        key_decisions = analysis.get("key_decisions", [])
        
        st.markdown("<h2>Analysis Results</h2>", unsafe_allow_html=True)
        
        # Meeting Summary
        st.markdown("#### Meeting Summary")
        st.markdown(
            f'<div class="summary-box">{summary}</div>',
            unsafe_allow_html=True
        )
        
        st.markdown("---")
        # Key Decisions
        if key_decisions:
            st.markdown("#### Key Decisions")

            decisions_html = "<ul>"

            for decision in key_decisions:
                decisions_html += f"<li>{decision}</li>"

            decisions_html += "</ul>"

            st.markdown(
                f'<div class="summary-box">{decisions_html}</div>',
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
                st.markdown("### Task Details")

                for i, task in enumerate(tasks, 1):

                    with st.expander(f"📌 {i}. {task.get('task_title', 'Task')}"):

                        st.write("**Description:**")
                        st.write(task.get("description", "Not Available"))

                        st.write("**Priority:**")
                        st.write(task.get("priority", "Unknown"))

                        st.write("**Team:**")
                        st.write(task.get("team", "Unknown"))

                        st.write("**Deadline:**")
                        st.write(task.get("deadline", "Not Mentioned"))

                        st.write("**Depends On:**")
                        st.write(task.get("depends_on", "None"))

                        st.write("**Reason for Extraction:**")
                        st.write(task.get("reason", "Not Available"))
            
            st.markdown("---")
            
            # Action buttons
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("Start Over", use_container_width=True):
                    st.session_state.workflow_step = "input"
                    st.session_state.transcript = ""
                    st.session_state.analysis = None
                    st.rerun()
            
            with col2:
                if st.session_state.github_enabled and st.session_state.github_repo:
                    if st.button("Export to GitHub", use_container_width=True, type="primary"):
                        st.session_state.workflow_step = "export_github"
                        st.rerun()
                else:
                    st.button("Export to GitHub", use_container_width=True, disabled=True)

            with col3:
                if st.session_state.jira_enabled:
                    if st.button("Export to Jira", use_container_width=True, type="primary"):
                        st.session_state.workflow_step = "export_jira"
                        st.rerun()
                else:
                    st.button("Export to Jira", use_container_width=True, disabled=True)

# ============================================================================
# WORKFLOW: STEP 4 - EXPORT TO GITHUB
# ============================================================================

elif st.session_state.workflow_step == "export_github":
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
                        st.error(f"✗ {task.get('task_title')}: {msg}")
                    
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
# WORKFLOW: STEP 5 - EXPORT TO JIRA
# ============================================================================

elif st.session_state.workflow_step == "export_jira":
    if st.session_state.analysis is None:
        st.error("No analysis available.")
        st.rerun()
    else:
        analysis = st.session_state.analysis
        tasks = analysis.get("tasks", [])
        summary = analysis.get("meeting_summary", "")

        st.markdown("<h2>Export to Jira</h2>", unsafe_allow_html=True)
        st.markdown(f"Creating tickets in: **{JIRA_PROJECT_KEY or 'Unknown project'}**")

        st.markdown("---")
        st.markdown("#### Select Tasks to Export")

        if "jira_tasks_to_export" not in st.session_state:
            st.session_state.jira_tasks_to_export = {i: True for i in range(len(tasks))}

        for idx, task in enumerate(tasks):
            st.session_state.jira_tasks_to_export[idx] = st.checkbox(
                task.get('task_title', f'Task {idx + 1}'),
                value=st.session_state.jira_tasks_to_export.get(idx, True),
                key=f"jira_task_{idx}"
            )

        st.markdown("---")

        selected_count = sum(1 for v in st.session_state.jira_tasks_to_export.values() if v)
        st.markdown(f"**{selected_count} task(s) selected**")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Cancel", use_container_width=True):
                st.session_state.workflow_step = "results"
                st.rerun()

        with col2:
            if st.button("Create Jira Tickets", use_container_width=True, type="primary", disabled=selected_count == 0):
                st.markdown("---")
                st.markdown("#### Creating Jira Tickets...")

                progress_bar = st.progress(0)
                created = 0
                failed = 0

                tasks_to_create = [tasks[i] for i in range(len(tasks)) if st.session_state.jira_tasks_to_export.get(i, False)]

                for idx, task in enumerate(tasks_to_create, 1):
                    success, msg = create_jira_issue(
                        task.get('task_title', 'Task'),
                        task.get('description', ''),
                        summary,
                        task.get('priority', 'Medium')
                    )

                    if success:
                        created += 1
                        st.success(f"✓ {task.get('task_title', 'Task')} → {msg}")
                    else:
                        failed += 1
                        st.error(f"✗ {task.get('task_title', 'Task')}: {msg}")

                    progress_bar.progress(idx / len(tasks_to_create))

                st.markdown("---")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f'<div class="metric-box"><div class="metric-value">{created}</div><div class="metric-label">Created</div></div>', unsafe_allow_html=True)
                with col2:
                    st.markdown(f'<div class="metric-box"><div class="metric-value">{failed}</div><div class="metric-label">Failed</div></div>', unsafe_allow_html=True)
                with col3:
                    success_rate = (created / len(tasks_to_create) * 100) if tasks_to_create else 0
                    st.markdown(f'<div class="metric-box"><div class="metric-value">{success_rate:.0f}%</div><div class="metric-label">Success</div></div>', unsafe_allow_html=True)

                st.markdown("---")
                st.success("Jira ticket creation complete!")

                if st.button("Start Over", use_container_width=True):
                    st.session_state.workflow_step = "input"
                    st.session_state.transcript = ""
                    st.session_state.analysis = None
                    st.session_state.jira_tasks_to_export = {}
                    st.rerun()

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: #9ca3af; font-size: 0.85rem;">Meeting to Action • Powered by Ollama</p>',
    unsafe_allow_html=True
)
