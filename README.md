# AI Meeting-to-Action System for Engineering Teams

A smart Streamlit application that transforms meeting discussions into actionable engineering tasks and automatically creates GitHub issues. Powered by Claude Haiku, OpenAI Whisper, spaCy, and GitHub API.

## 🎯 Overview

This system implements a complete pipeline:

```
Input (Text/Audio)
    ↓
Speech-to-Text (Whisper)
    ↓
Text Preprocessing (spaCy)
    ↓
Analysis & Task Extraction (Claude Haiku)
    ↓
JSON Structuring
    ↓
GitHub Issue Creation
    ↓
Results Dashboard (Streamlit)
```

## ✨ Features

- **Audio & Text Input**: Upload audio files or paste meeting transcripts
- **Automatic Transcription**: OpenAI Whisper converts audio to text
- **Smart Preprocessing**: spaCy cleans and structures text for analysis
- **AI Analysis**: Claude Haiku analyzes meetings and extracts tasks
- **GitHub Integration**: Automatically create issues from extracted tasks
- **Jira Integration**: Optionally create Jira tickets from the same extracted tasks
- **Clean Dashboard**: Streamlit UI displays summaries, tasks, and statuses
- **Structured Output**: All tasks exported as JSON with metadata

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend / UI | Streamlit |
| Speech-to-Text | OpenAI Whisper |
| Text Preprocessing | spaCy |
| LLM | Claude Haiku 4.5 (Anthropic API) |
| GitHub Integration | PyGithub |
| Task Format | JSON |

## 📋 Project Structure

```
duologic-meeting-to-action-system/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── .env.example             # Environment variables template
├── README.md                # This file
├── .env                     # Your actual API keys (create from .env.example)
└── .gitignore              # Git ignore patterns
```

## 🚀 Quick Start

### 1. Clone or Extract Project

```bash
cd "~/OneDrive/Documents/Duologic-meeting-to-action system"
```

### 2. Create Virtual Environment

```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- **streamlit** - Web framework
- **anthropic** - Claude API client
- **openai-whisper** - Audio transcription
- **spacy** - NLP preprocessing
- **PyGithub** - GitHub API
- **python-dotenv** - Environment variable management

### 4. Configure API Keys

Copy the template and add your keys:

```bash
cp .env.example .env
```

Edit `.env` and add:

```env
ANTHROPIC_API_KEY=your_key_here
GITHUB_TOKEN=your_token_here  # Optional
JIRA_URL=your_jira_url_here  # Optional
JIRA_EMAIL=your_jira_email_here  # Optional
JIRA_API_TOKEN=your_jira_api_token_here  # Optional
JIRA_PROJECT_KEY=your_jira_project_key_here  # Optional
```

#### Getting API Keys

**Anthropic API Key:**
1. Go to https://console.anthropic.com/
2. Sign up or log in
3. Generate API key from settings
4. Copy and paste into `.env`

**GitHub Token (Optional):**
1. Go to https://github.com/settings/tokens
2. Click "Generate new token (classic)"
3. Select scopes: `repo` (full control of private repositories)
4. Copy token to `.env`

### 5. Download spaCy Language Model

```bash
python -m spacy download en_core_web_sm
```

### 6. Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📖 Usage Guide

### Tab 1: Input

**Choose input method:**

- **Text Transcript**: Paste your meeting notes
- **Audio Upload**: Upload MP3, WAV, M4A, or FLAC files
  - Click "Transcribe Audio" to convert to text

### Tab 2: Analysis

**Analyze the meeting:**

1. Click "Analyze Meeting"
2. System will:
   - Preprocess text with spaCy
   - Send to Claude Haiku for analysis
   - Extract tasks and summary

**Review results:**

- Meeting summary (auto-generated)
- Extracted tasks with:
  - Task title
  - Description
  - Priority (High/Medium/Low)
  - Responsible team

### Tab 3: Create Issues

**Convert tasks to GitHub issues:**

1. Enable GitHub Integration (sidebar)
2. Enter repository name (format: `owner/repo`)
3. Select which tasks to convert
4. Click "Create GitHub Issues"
5. Issues appear in your GitHub repository

## 🔧 Code Structure

### Main Functions

**Speech-to-Text:**
```python
def transcribe_audio(audio_file) -> str
```
Converts audio files to text using Whisper

**Text Preprocessing:**
```python
def preprocess_text(text: str) -> Dict
```
Cleans text, removes noise, structures sentences with spaCy

**Analysis & Extraction:**
```python
def analyze_meeting_with_claude(transcript: str) -> Dict
```
Sends text to Claude Haiku, returns JSON with summary and tasks

**Task Parsing:**
```python
def parse_tasks(analysis_result: Dict) -> Tuple
```
Validates and structures extracted tasks

**GitHub Integration:**
```python
def create_github_issue(repo_name, task_title, description, meeting_summary, priority) -> Tuple
```
Creates GitHub issues from extracted tasks

## 🎯 Example Workflow

### Input:
```
Meeting Transcript:
"We discussed the need to implement caching for the API responses. 
John mentioned we should also refactor the database query for user lookups. 
Priority is to get caching done by end of month for the critical endpoints."
```

### Claude Analysis Output:
```json
{
  "meeting_summary": "Team discussed API performance improvements including response caching and database query optimization.",
  "tasks": [
    {
      "task_title": "Implement API response caching",
      "description": "Add caching layer for API responses to improve performance. Focus on critical endpoints first.",
      "priority": "High",
      "team": "Backend"
    },
    {
      "task_title": "Refactor user lookup queries",
      "description": "Optimize database queries for user lookups with better indexing and query structure.",
      "priority": "High",
      "team": "Database"
    }
  ]
}
```

### GitHub Issues Created:
- **[H] Implement API response caching** - Automatically created in your repo
- **[H] Refactor user lookup queries** - Automatically created in your repo

## 🔐 Security Notes

- Never commit `.env` file to version control
- API keys are loaded from environment variables only
- GitHub token is optional - system works without GitHub integration
- Audio files are processed with temporary storage and cleaned up automatically

## 🐛 Troubleshooting

### Issue: "ANTHROPIC_API_KEY not found"
**Solution:** 
- Create `.env` file from `.env.example`
- Add your Anthropic API key
- Restart the app

### Issue: Whisper model downloads very slowly
**Solution:**
- First time is normal (downloads ~140MB)
- Subsequent runs use cached model
- Consider using smaller model: change `whisper.load_model("base")` to `whisper.load_model("tiny")`

### Issue: GitHub integration errors
**Solution:**
- Verify token has `repo` scope
- Check repository name format: `owner/repo`
- Ensure you have write access to repository

### Issue: spaCy model not found
**Solution:**
```bash
python -m spacy download en_core_web_sm
```

## 📊 Performance Tips

1. **Audio Processing**: Larger files take longer - typical 1-hour meeting takes 2-5 minutes
2. **spaCy Preprocessing**: Usually completes in <1 second
3. **Claude Analysis**: Takes 5-15 seconds depending on transcript length
4. **GitHub creation**: ~1 second per issue

## 🔄 Customization

### Change Claude Model
Edit line in `analyze_meeting_with_claude()`:
```python
model="claude-3-5-haiku-20241022"  # Change this
```

Available models:
- `claude-3-5-haiku-20241022` (fastest, recommended)
- `claude-3-opus-20250219` (most capable)
- `claude-3-sonnet-20240229` (balanced)

### Change Whisper Model
Edit line in `transcribe_audio()`:
```python
model = whisper.load_model("base")  # Change "base" to:
```

Options:
- `"tiny"` - fastest, lower quality (~39M)
- `"base"` - balanced (default, ~140M)
- `"small"` - better quality (~466M)
- `"medium"` - high quality (~1.4G)

### Customize Task JSON Format
Modify the system prompt in `analyze_meeting_with_claude()` to add/remove fields

## 📝 API Usage & Costs

### Anthropic (Claude Haiku)
- ~$0.80 per million input tokens
- ~$0.40 per million output tokens
- Average meeting (5min): ~$0.001-$0.005

### OpenAI (Whisper)
- $0.006 per minute of audio
- No monthly fee, pay-as-you-go

### GitHub API
- Free for public/private repositories
- Unlimited API calls

## 🤝 Contributing

This is a hackathon prototype. Feel free to extend with:
- Additional LLM models
- Slack/Teams integration
- Task management system integration (Jira, Asana)
- Meeting recording with real-time analysis
- Multi-language support

## 📄 License

MIT License - Use freely for hackathons and projects

## 🎓 Learning Resources

- [Streamlit Documentation](https://docs.streamlit.io/)
- [Anthropic API Guide](https://docs.anthropic.com/)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [spaCy Guide](https://spacy.io/)
- [PyGithub Documentation](https://pygithub.readthedocs.io/)

---

**Built for Engineering Teams** • Hackathon Ready • Production Deployable
