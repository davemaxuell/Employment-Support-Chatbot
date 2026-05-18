import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import { apiUrl } from '../api';

const CVAnalysis = ({ useLightModel }) => {
    const [file, setFile] = useState(null);
    const [jobDescription, setJobDescription] = useState('');
    const [result, setResult] = useState('');
    const [loading, setLoading] = useState(false);
    const [extractedSkills, setExtractedSkills] = useState('');
    const [showJobButton, setShowJobButton] = useState(false);

    const handleFileChange = (e) => {
        if (e.target.files) {
            setFile(e.target.files[0]);
            // Clear previous results when new file is uploaded
            setResult('');
            setShowJobButton(false);
            setExtractedSkills('');
        }
    };

    const handleAnalyze = async () => {
        if (!file || !jobDescription) return;

        setLoading(true);
        setResult('');
        setShowJobButton(false);
        setExtractedSkills('');

        const formData = new FormData();
        formData.append('file', file);
        formData.append('job_description', jobDescription);
        formData.append('model_name', useLightModel ? 'exaone3.5:2.4b' : 'exaone3.5:7.8b');

        try {
            const response = await fetch(apiUrl('/analyze-cv'), {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                const errorData = await response.json().catch(() => ({ detail: '분석 실패' }));
                throw new Error(errorData.detail || '분석 실패');
            }

            if (!response.body) {
                throw new Error('스트리밍 응답을 읽을 수 없습니다.');
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder();

            while (true) {
                const { value, done } = await reader.read();
                if (done) break;
                const chunk = decoder.decode(value, { stream: true });
                setResult((prev) => prev + chunk);
            }
        } catch (error) {
            console.error(error);
            setResult(`오류: ${error.message}`);
        } finally {
            setLoading(false);
        }
    };

    const handleFindJobs = async () => {
        if (!extractedSkills) return;

        const formData = new FormData();
        formData.append('skills', extractedSkills);

        try {
            const response = await fetch(apiUrl('/search-jobs-by-skills'), {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                throw new Error('채용 공고 검색 실패');
            }

            const data = await response.json();

            // Dispatch custom event to add job results to chatbot
            const event = new CustomEvent('addJobResults', {
                detail: {
                    message: data.formatted_message,
                    jobCount: data.job_count
                }
            });
            window.dispatchEvent(event);

        } catch (error) {
            console.error(error);
            alert('채용 공고 검색 중 오류가 발생했습니다.');
        }
    };

    // Filter out <thought> or <thinking> tags (including partials during streaming)
    const cleanResult = result.replace(/<(thought|thinking)>[\s\S]*?(<\/(thought|thinking)>|$)/g, '').trim();

    // Extract summary fields
    const summaryMatch = cleanResult.match(/<summary>([\s\S]*?)<\/summary>/);
    const summaryContent = summaryMatch ? summaryMatch[1] : '';

    // Remove <summary> block and any <analysis>/<answer> tags
    // We use a more robust replacement to ensure we don't leave residual newlines or break markdown
    let mainContent = cleanResult
        .replace(/<summary>[\s\S]*?<\/summary>/g, '')
        .replace(/<\/?(analysis|answer)>/g, '')
        .trim();

    // Ensure proper spacing for markdown headers if the model forgot them
    mainContent = mainContent.replace(/(^|\n)#{1,6}(?=[^\s#])/g, '$1$& ');

    const getTagContent = (tag, text) => {
        const match = text.match(new RegExp(`<${tag}>([\\s\\S]*?)<\\/${tag}>`));
        return match ? match[1].trim() : '';
    };

    const fit = getTagContent('fit', summaryContent);
    const skills = getTagContent('skills', summaryContent);
    const missing = getTagContent('missing', summaryContent);
    const improvement = getTagContent('improvement', summaryContent);

    // Update skills and show button when analysis completes
    React.useEffect(() => {
        if (skills && skills !== '-' && !loading) {
            setExtractedSkills(skills);
            setShowJobButton(true);
        }
    }, [skills, loading]);

    return (
        <div className="cv-analysis-container">
            <div className="input-section">
                <h3>이력서 업로드 (PDF)</h3>
                <input type="file" accept=".pdf" onChange={handleFileChange} className="file-input" />

                <h3>목표 직무 설명</h3>
                <textarea
                    value={jobDescription}
                    onChange={(e) => setJobDescription(e.target.value)}
                    placeholder="직무 설명을 여기에 붙여넣으세요..."
                    className="job-input"
                    rows={6}
                />

                <button onClick={handleAnalyze} disabled={loading || !file || !jobDescription} className="analyze-btn">
                    {loading ? '분석 중...' : '이력서 분석'}
                </button>

                {showJobButton && (
                    <button onClick={handleFindJobs} className="find-jobs-btn">
                        🔍 이력서 기반 채용공고 찾기
                    </button>
                )}
            </div>

            <div className="result-section">
                <div className="summary-card">
                    <div className="summary-item">
                        <span className="summary-label">직무 적합도</span>
                        <span className="summary-value highlight">{fit || '-'}</span>
                    </div>
                    <div className="summary-item">
                        <span className="summary-label">갖춘 능력</span>
                        <span className="summary-value">{skills || '-'}</span>
                    </div>
                    <div className="summary-item">
                        <span className="summary-label">부족한 영역</span>
                        <span className="summary-value">{missing || '-'}</span>
                    </div>
                    <div className="summary-item">
                        <span className="summary-label">개선할 점</span>
                        <span className="summary-value">{improvement || '-'}</span>
                    </div>
                </div>

                <h3>분석 결과</h3>
                <div className="result-content">
                    {mainContent ? <ReactMarkdown>{mainContent}</ReactMarkdown> : <p className="placeholder">결과가 여기에 표시됩니다...</p>}
                </div>
            </div>
        </div>
    );
};

export default CVAnalysis;
