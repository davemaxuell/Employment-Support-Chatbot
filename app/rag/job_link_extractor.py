# job_link_extractor.py
from typing import List, Dict

def extract_job_links(chunks: List[Dict]) -> List[Dict[str, str]]:
    """
    Extracts job posting links and company names from RAG chunks.
    Returns a list of dicts with 'company', 'job_category', and 'link'.
    """
    job_links = []
    
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        
        # Check if this is a job posting
        if meta.get("link") and meta.get("company_name"):
            job_links.append({
                "company": meta.get("company_name", "회사명 미상"),
                "job_category": meta.get("job_category", "직무 미상"),
                "link": meta.get("link", ""),
                "description": meta.get("description", "")[:100] if meta.get("description") else ""
            })
    
    return job_links

def format_job_links_markdown(job_links: List[Dict[str, str]]) -> str:
    """
    Formats job links as markdown for display.
    """
    if not job_links:
        return ""
    
    output = "### 📋 채용 공고 링크\n\n"
    
    for i, job in enumerate(job_links, 1):
        company = job.get("company", "회사명 미상")
        category = job.get("job_category", "직무 미상")
        link = job.get("link", "")
        desc = job.get("description", "")
        
        output += f"{i}. **[{company} - {category}]({link})**\n"
        if desc:
            output += f"   {desc}...\n"
        output += "\n"
    
    return output
