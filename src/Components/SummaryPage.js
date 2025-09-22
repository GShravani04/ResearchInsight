import React, { useEffect, useState } from 'react';
import BlocksBelowSummary from './BlocksBelowSummary';
import SearchBar from './SearchBar';
import './CSS/SummaryPage.css';
import Footer from './Footer';
import { useLocation } from 'react-router-dom';

const SummaryPage = () => {
    const [summary, setSummary] = useState('');
    const [loading, setLoading] = useState(true);
    const [showFull, setShowFull] = useState(false); // NEW: Toggle state
    const location = useLocation();

    useEffect(() => {
        window.scrollTo(0, 0);
        if (location.state && location.state.summary) {
            setSummary(location.state.summary);
        }
        setLoading(false);
    }, [location]);

    const handleSearch = (query) => {
        console.log('Search query:', query);
    };

    // Split the summary into sentences
    const summarySentences = summary.split('. ');
    const previewSentences = summarySentences.slice(0, 3).join('. ') + (summarySentences.length > 3 ? '...' : '');
    
    return (
        <>
            <div className='header-margin'>
                <h1>Your Summary will be displayed here below</h1>
            </div>

            <div className="summary-page-container">
                {loading ? (
                    <div className="loading-spinner"></div>
                ) : (
                    <div className="rectangle-box">
                        <div className="text-aligning">
                            <p className="summary-text">
                                {showFull ? summary : previewSentences}
                            </p>
                            {summarySentences.length > 3 && (
                                <button className="read-more-btn" onClick={() => setShowFull(!showFull)}>
                                    {showFull ? 'Read Less ▲' : 'Read More ▼'}
                                </button>
                            )}
                        </div>
                    </div>
                )}
            </div>

            <BlocksBelowSummary />
            <SearchBar onSearch={handleSearch} />
            <Footer />
        </>
    );
};

export default SummaryPage;
