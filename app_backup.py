"""
AI Meeting-to-Action System for Engineering Teams
Streamlit application that transcribes meetings, analyzes them with Claude Haiku,
extracts actionable tasks, and creates GitHub issues automatically.
"""

import os
import json
import tempfile
from pathlib import Path
from typing import List, Dict, Tuple

import streamlit as st
import ollama
from github import Github, GithubException
import whisper


# ==============================================================================
# CONFIGURATION AND INITIALIZATION
# ==============================================================================

# Page configuration
st.set_page_config(
    page_title="AI Meeting-to-Action System",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Keys from environment
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

# Ollama model to use (runs locally, free)
OLLAMA_MODEL = "mistral"  # Can be changed to: llama2, neural-chat, orca-mini, etc.
OLLAMA_BASE_URL = "http://localhost:11434"  # Default Ollama server URL

# Initialize ollama_available as False, will check later
ollama_available = False


# ==============================================================================
# TEXT PREPROCESSING PIPELINE
# ==============================================================================

def preprocess_text(text: str) -> Dict[str, any]:
    """
    Preprocess text using simple string operations.
    Cleans the transcript, splits into sentences, and removes noise.
    
    Args:
        text: Raw text to preprocess
        
    Returns:
        Dictionary containing preprocessed information
    """
    
    # Remove extra whitespace
    cleaned_text = " ".join(text.split())
    
    # Split into sentences (simple approach using common delimiters)
    sentences = [s.strip() for s in cleaned_text.replace("?", ".").replace("!", ".").split(".")]
    sentences = [s for s in sentences if len(s.strip()) > 0]
    
    # Remove very short sentences (likely noise)
    sentences = [s for s in sentences if len(s.split()) > 3]
    
    # Reconstruct cleaned text
    cleaned_text = " ".join(sentences)
    
    return {
        "original_length": len(text),
        "cleaned_length": len(cleaned_text),
        "sentence_count": len(sentences),
        "cleaned_text": cleaned_text
    }

def transcribe_audio(audio_file) -> str:
    """
    Transcribe audio file using OpenAI Whisper.
    
    Args:
        audio_file: Streamlit uploaded file object
        
    Returns:
        Transcribed text from the audio
    """
    try:
        # Load Whisper model (base model for balance between speed and quality)
        with st.spinner("Loading Whisper model..."):
            model = whisper.load_model("base")
        
        # Save audio file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
            tmp_file.write(audio_file.getbuffer())
            tmp_path = tmp_file.name
        
        try:
            # Transcribe using Whisper
            with st.spinner("Transcribing audio..."):
                result = model.transcribe(tmp_path)
                transcript = result["text"]
            
            return transcript
        
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    
    except Exception as e:
        st.error(f"Error transcribing audio: {str(e)}")
        return None


# ==============================================================================
# TEXT PREPROCESSING PIPELINE
# ==============================================================================

def preprocess_text(text: str) -> Dict[str, any]:
    """
    Preprocess text using spaCy.
    Cleans the transcript, splits into sentences, and removes noise.
    
    Args:
        text: Raw text to preprocess
        
    Returns:
        Dictionary containing preprocessed information
    """
    nlp = load_spacy_model()
    
    # Process text with spaCy
    doc = nlp(text)
    
    # Extract sentences
    sentences = [sent.text.strip() for sent in doc.sents]
    
    # Remove very short sentences (likely noise)
    sentences = [s for s in sentences if len(s.split()) > 3]
    
    # Reconstruct cleaned text
    cleaned_text = " ".join(sentences)
    
    return {
        "original_length": len(text),
        "cleaned_length": len(cleaned_text),
        "sentence_count": len(sentences),
        "cleaned_text": cleaned_text
    }


# ==============================================================================
# CLAUDE HAIKU ANALYSIS AND TASK EXTRACTION
# ==============================================================================

def analyze_meeting_with_ollama(transcript: str) -> Dict:
    """
    Analyze meeting transcript and extract tasks using Ollama (local LLM).
    Returns meeting summary and structured task list.
    
    Args:
        transcript: Meeting transcript text
        
    Returns:
        Dictionary with meeting_summary and tasks list
    """
    
    # System prompt that forces Ollama to return only valid JSON
    system_prompt = """You are an expert at analyzing engineering meeting transcripts.
Your task is to:
1. Summarize the meeting in 2-3 sentences
2. Extract all actionable engineering tasks with these fields:
   - task_title: concise title (max 10 words)
   - description: detailed description (1-2 sentences)
   - priority: High, Medium, or Low (infer from context)
   - team: team responsible or "Unknown" if not mentioned

CRITICAL: Return ONLY valid JSON in this exact format, no other text, no markdown:
{
    "meeting_summary": "summary text",
    "tasks": [
        {
            "task_title": "title",
            "description": "description",
            "priority": "High",
            "team": "team name"
        }
    ]
}
"""
    
    # Create user message
    user_message = f"""Analyze this meeting transcript and extract actionable tasks:

{transcript}

Return ONLY the JSON object, no markdown, no extra text."""
    
    try:
        if not ollama_available:
            st.error("❌ Ollama is not running. Please start Ollama first with: ollama serve")
            return {
                "meeting_summary": "Error: Ollama not available",
                "tasks": []
            }
        
        with st.spinner(f"Analyzing meeting with {OLLAMA_MODEL}..."):
            response = ollama.generate(
                model=OLLAMA_MODEL,
                prompt=f"{system_prompt}\n\n{user_message}",
                stream=False,
                system=system_prompt
            )
        
        # Extract response text
        response_text = response.get('response', '')
        
        # Try to parse JSON from response
        # Ollama sometimes adds extra text, so we try to extract JSON
        import json
        
        # Look for JSON in the response
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1
        
        if json_start != -1 and json_end > json_start:
            json_str = response_text[json_start:json_end]
            result = json.loads(json_str)
        else:
            st.warning("Could not parse JSON from Ollama response. Using default structure.")
            result = {
                "meeting_summary": response_text[:200],
                "tasks": []
            }
        
        return result
    
    except json.JSONDecodeError as e:
        st.error(f"Error parsing Ollama response as JSON: {str(e)}")
        return {
            "meeting_summary": "Error parsing analysis",
            "tasks": []
        }
    except Exception as e:
        st.error(f"Error communicating with Ollama: {str(e)}")
        return {
            "meeting_summary": "Error analyzing meeting",
            "tasks": []
        }


def parse_tasks(analysis_result: Dict) -> Tuple[str, List[Dict]]:
    """
    Parse and validate tasks from Ollama analysis result.
    
    Args:
        analysis_result: Output from analyze_meeting_with_ollama
        
    Returns:
        Tuple of (meeting_summary, validated_tasks_list)
    """
    summary = analysis_result.get("meeting_summary", "No summary available")
    tasks = analysis_result.get("tasks", [])
    
    # Validate and normalize tasks
    validated_tasks = []
    for task in tasks:
        if isinstance(task, dict):
            validated_task = {
                "task_title": task.get("task_title", "Untitled Task"),
                "description": task.get("description", "No description provided"),
                "priority": task.get("priority", "Medium"),
                "team": task.get("team", "Unknown")
            }
            validated_tasks.append(validated_task)
    
    return summary, validated_tasks


# ==============================================================================
# GITHUB INTEGRATION
# ==============================================================================

def create_github_issue(
    repo_name: str,
    task_title: str,
    description: str,
    meeting_summary: str,
    priority: str
) -> Tuple[bool, str]:
    """
    Create a GitHub issue for an extracted task.
    
    Args:
        repo_name: GitHub repository name (format: owner/repo)
        task_title: Title of the task
        description: Task description
        meeting_summary: Original meeting summary context
        priority: Task priority level
        
    Returns:
        Tuple of (success: bool, message: str)
    """
    if not GITHUB_TOKEN:
        return False, "GitHub token not configured"
    
    try:
        # Authenticate with GitHub
        g = Github(GITHUB_TOKEN)
        repo = g.get_user().get_repo(repo_name.split("/")[-1])
        
        # Create issue body with context
        issue_body = f"""**From Meeting Analysis**

**Priority:** {priority}

**Description:**
{description}

---

**Meeting Context:**
{meeting_summary}

*This issue was automatically created by the AI Meeting-to-Action System.*
"""
        
        # Create the issue
        issue = repo.create_issue(
            title=f"[{priority[0]}] {task_title}",
            body=issue_body
        )
        
        return True, f"Issue created: {issue.html_url}"
    
    except GithubException as e:
        return False, f"GitHub error: {str(e)}"
    except Exception as e:
        return False, f"Error creating issue: {str(e)}"


# ==============================================================================
# STREAMLIT UI AND MAIN APPLICATION
# ==============================================================================

def main():
    """Main Streamlit application"""
    
    # Check if Ollama is accessible (do this inside main to avoid import issues)
    global ollama_available
    try:
        if not ollama_available:  # Only check once
            ollama.show(OLLAMA_MODEL)
            ollama_available = True
    except:
        ollama_available = False
    
    # Title
    st.title("📋 AI Meeting-to-Action System")
    st.markdown("Convert meeting discussions into actionable engineering tasks and GitHub issues")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # GitHub configuration (optional)
        github_enabled = st.checkbox("Enable GitHub Integration", value=GITHUB_TOKEN is not None)
        github_repo = ""
        if github_enabled:
            github_repo = st.text_input(
                "GitHub Repository",
                placeholder="owner/repo-name",
                help="Enter the repository where issues will be created"
            )
        
        st.divider()
        st.markdown("**API Keys Status:**")
        st.success("✓ Ollama (Local) configured") if ollama_available else st.error("✗ Ollama not running")
        st.success("✓ GitHub API configured") if GITHUB_TOKEN else st.warning("⊘ GitHub API optional")
        
        st.divider()
        st.markdown("**Ollama Settings:**")
        st.info(f"Model: `{OLLAMA_MODEL}`\nURL: `{OLLAMA_BASE_URL}`")
        st.caption("To start Ollama: Run `ollama serve` in a terminal")
    
    # Main content area - Create tabs
    tab1, tab2, tab3 = st.tabs(["📥 Input", "📊 Analysis", "🚀 Create Issues"])
    
    # ============================================================================
    # TAB 1: INPUT
    # ============================================================================
    with tab1:
        st.subheader("Meeting Input Options")
        
        input_method = st.radio(
            "Choose input method:",
            ["Text Transcript", "Audio Upload"],
            horizontal=True
        )
        
        transcript = None
        
        if input_method == "Text Transcript":
            st.info("Paste or type your meeting transcript below")
            transcript = st.text_area(
                "Meeting Transcript",
                height=300,
                placeholder="Paste your meeting transcript here...",
                key="transcript_input"
            )
        
        else:  # Audio Upload
            st.info("Upload an audio file (MP3, WAV, M4A, etc.)")
            audio_file = st.file_uploader(
                "Upload audio file",
                type=["mp3", "wav", "m4a", "flac", "ogg"]
            )
            
            if audio_file is not None:
                st.audio(audio_file)
                if st.button("🎙️ Transcribe Audio", key="transcribe_btn"):
                    transcript = transcribe_audio(audio_file)
                    if transcript:
                        st.session_state.transcript = transcript
                        st.success("Audio transcribed successfully!")
                        st.markdown("**Transcript:**")
                        st.text_area(
                            "Generated Transcript",
                            value=transcript,
                            height=200,
                            disabled=True,
                            key="transcript_display"
                        )
            
            # Use stored transcript if available
            if "transcript" in st.session_state:
                transcript = st.session_state.transcript
    
    # ============================================================================
    # TAB 2: ANALYSIS
    # ============================================================================
    with tab2:
        st.subheader("Meeting Analysis")
        
        col1, col2 = st.columns([2, 1])
        with col1:
            analyze_btn = st.button(
                "🔍 Analyze Meeting",
                type="primary",
                key="analyze_btn",
                use_container_width=True
            )
        
        if analyze_btn:
            if not transcript:
                st.error("Please provide a meeting transcript first!")
            else:
                # Step 1: Preprocess text
                with st.spinner("Step 1: Preprocessing text..."):
                    preprocess_result = preprocess_text(transcript)
                    st.success(f"Preprocessed text: {preprocess_result['sentence_count']} sentences")
                
                # Step 2: Analyze with Ollama
                with st.spinner("Step 2: Analyzing meeting with local Ollama model..."):
                    analysis = analyze_meeting_with_ollama(preprocess_result["cleaned_text"])
                    st.session_state.analysis = analysis
                    st.session_state.summary = analysis.get("meeting_summary", "")
                    st.session_state.tasks = analysis.get("tasks", [])
                
                st.success("Analysis complete!")
        
        # Display analysis results
        if "analysis" in st.session_state:
            st.divider()
            
            # Meeting Summary
            st.subheader("📝 Meeting Summary")
            st.info(st.session_state.summary)
            
            # Extracted Tasks
            st.subheader("✅ Extracted Tasks")
            
            tasks = st.session_state.tasks
            
            if not tasks:
                st.warning("No tasks extracted from the meeting.")
            else:
                st.success(f"Found {len(tasks)} actionable tasks")
                
                for idx, task in enumerate(tasks, 1):
                    with st.container():
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.markdown(f"**Task {idx}: {task['task_title']}**")
                            st.markdown(f"📝 {task['description']}")
                            st.markdown(f"🎯 Team: `{task['team']}`")
                        with col2:
                            priority = task['priority']
                            if priority == "High":
                                st.error(f"🔴 {priority}")
                            elif priority == "Medium":
                                st.warning(f"🟠 {priority}")
                            else:
                                st.success(f"🟢 {priority}")
                        st.divider()
    
    # ============================================================================
    # TAB 3: CREATE GITHUB ISSUES
    # ============================================================================
    with tab3:
        st.subheader("Create GitHub Issues")
        
        if not github_enabled or not github_repo:
            st.warning(
                "GitHub integration not configured. "
                "Enable it in the sidebar and provide repository name to create issues."
            )
        else:
            if "tasks" not in st.session_state or not st.session_state.tasks:
                st.info("Complete the analysis in the 'Analysis' tab first to create issues.")
            else:
                st.info(f"Ready to create issues in: `{github_repo}`")
                
                tasks = st.session_state.tasks
                summary = st.session_state.summary
                
                # Option to select which tasks to create
                st.subheader("Select tasks to convert to issues:")
                tasks_to_create = []
                
                for idx, task in enumerate(tasks, 1):
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        selected = st.checkbox(
                            f"Task {idx}: {task['task_title']}",
                            value=True,
                            key=f"task_select_{idx}"
                        )
                        if selected:
                            tasks_to_create.append(task)
                    
                    with col2:
                        priority_colors = {
                            "High": "🔴",
                            "Medium": "🟠",
                            "Low": "🟢"
                        }
                        st.markdown(priority_colors.get(task['priority'], "⚪"))
                
                st.divider()
                
                # Create issues button
                if st.button(
                    f"🚀 Create {len(tasks_to_create)} GitHub Issue(s)",
                    type="primary",
                    use_container_width=True
                ):
                    if not tasks_to_create:
                        st.warning("Select at least one task!")
                    else:
                        created_count = 0
                        failed_count = 0
                        
                        progress_bar = st.progress(0)
                        results_placeholder = st.empty()
                        
                        for idx, task in enumerate(tasks_to_create):
                            success, message = create_github_issue(
                                repo_name=github_repo,
                                task_title=task['task_title'],
                                description=task['description'],
                                meeting_summary=summary,
                                priority=task['priority']
                            )
                            
                            if success:
                                created_count += 1
                                st.success(f"✓ {task['task_title']}: {message}")
                            else:
                                failed_count += 1
                                st.error(f"✗ {task['task_title']}: {message}")
                            
                            progress_bar.progress((idx + 1) / len(tasks_to_create))
                        
                        st.divider()
                        st.info(f"Created: {created_count} issue(s) | Failed: {failed_count}")
    
    st.divider()
    st.markdown(
        """
        <div style="text-align: center; color: gray; font-size: 0.9rem;">
        AI Meeting-to-Action System • Powered by Ollama (Local), Whisper, and Streamlit • COMPLETELY FREE
        </div>
        """,
        unsafe_allow_html=True
    )


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    # Initialize session state
    if "transcript" not in st.session_state:
        st.session_state.transcript = None
    if "analysis" not in st.session_state:
        st.session_state.analysis = None
    
    main()
