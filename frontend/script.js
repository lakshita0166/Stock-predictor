document.addEventListener("DOMContentLoaded", () => {
    // --- DOM Element References ---
    const tickerInput = document.getElementById('ticker-input');
    const predictBtn = document.getElementById('predict-btn');
    const resultsContainer = document.getElementById('results-container');
    const startDateInput = document.getElementById('start-date');
    const endDateInput = document.getElementById('end-date');
    const moverTabs = document.querySelectorAll('.mover-tab');
    
    // --- API Endpoints ---
// --- API Endpoints --- (Replace these lines in your script.js)
const API_BASE_URL = 'http://127.0.0.1:5000';
const PREDICT_API_URL = `${API_BASE_URL}/predict`;
const MOVERS_API_URL = `${API_BASE_URL}/market-movers`;
const SEARCH_API_URL = `${API_BASE_URL}/search-stocks`;
const HEALTH_URL = `${API_BASE_URL}/health`;
const PORTFOLIO_API_URL = `${API_BASE_URL}/optimize-portfolio`;
const MODEL_PERFORMANCE_URL = `${API_BASE_URL}/api/model-performance`;
const ADVANCED_ANALYSIS_URL = `${API_BASE_URL}/advanced-analysis`;

    // --- Chart Instance Variables ---
    let priceChartInstance = null;
    let indicatorChartInstance = null;

    // --- Ngram Search Variables ---
    let searchTimeout = null;
    let suggestionsContainer = null;
    let currentSuggestions = [];
    let selectedSuggestionIndex = -1;

    // --- Set Default Dates ---
    const setDefaultDates = () => {
        const today = new Date();
        const oneYearAgo = new Date();
        oneYearAgo.setFullYear(today.getFullYear() - 1);
        
        endDateInput.value = today.toISOString().split('T')[0];
        startDateInput.value = oneYearAgo.toISOString().split('T')[0];
    };

    // MLflow Modal functionality
const mlflowBtn = document.getElementById('mlflow-btn');
const mlflowModal = document.getElementById('mlflow-modal');
const closeModal = mlflowModal.querySelector('.close');
const mlflowContent = document.getElementById('mlflow-content');

// Open MLflow modal
mlflowBtn.addEventListener('click', () => {
    mlflowModal.style.display = 'block';
    loadMLflowData();
});

// Close modal
closeModal.addEventListener('click', () => {
    mlflowModal.style.display = 'none';
});

// Close when clicking outside
window.addEventListener('click', (event) => {
    if (event.target === mlflowModal) {
        mlflowModal.style.display = 'none';
    }
});

// Load MLflow data
async function loadMLflowData() {
    try {
        mlflowContent.innerHTML = '<div class="loader"></div>';
        
        const response = await fetch(MODEL_PERFORMANCE_URL);
        const data = await response.json();
        
        mlflowContent.innerHTML = `
            <div class="mlflow-dashboard">
                <div class="mlflow-section">
                    <h4>📊 Model Performance</h4>
                    <div class="mlflow-metrics">
                        <div class="mlflow-metric">
                            <span class="metric-label">Best Model</span>
                            <span class="metric-value">${data.best_model || 'N/A'}</span>
                        </div>
                        <div class="mlflow-metric">
                            <span class="metric-label">Test MAE</span>
                            <span class="metric-value">${data.test_mae || '-'}%</span>
                        </div>
                        <div class="mlflow-metric">
                            <span class="metric-label">Status</span>
                            <span class="metric-value status-${data.training_status?.toLowerCase() || 'unknown'}">
                                ${data.training_status || 'Unknown'}
                            </span>
                        </div>
                    </div>
                </div>
                <div class="mlflow-section">
                    <h4>🔄 Recent Training Runs</h4>
                    <div class="training-info">
                        <p><strong>Last Trained:</strong> ${data.last_trained || 'Never'}</p>
                        <p><strong>Active Runs:</strong> ${data.active_runs || 0}</p>
                    </div>
                </div>
                <div class="mlflow-section">
                    <h4>🔍 Model Details</h4>
                    <div class="model-info">
                        <p>Primary Model: LSTM (0.96% MAE)</p>
                        <p>Backup Model: Transformer (1.05% MAE)</p>
                        <p>Uncertainty: Bayesian LSTM</p>
                    </div>
                </div>
            </div>
        `;
    } catch (error) {
        mlflowContent.innerHTML = `
            <div class="error-message">
                Failed to load MLflow data: ${error.message}
            </div>
        `;
    }
}

    // --- Health Check ---
    const checkServerHealth = async () => {
        try {
            const response = await fetch(HEALTH_URL);
            const data = await response.json();
            console.log('Server health:', data);
            return data.status === 'healthy';
        } catch (error) {
            console.error('Server health check failed:', error);
            return false;
        }
    };

    // Market status monitoring
async function updateMarketStatus() {
    const statusIndicator = document.querySelector('.status-indicator');
    const statusText = document.querySelector('.market-status span:last-child');
    
    try {
        // Use health check as market status proxy
        const isHealthy = await checkServerHealth();
        
        if (isHealthy) {
            statusIndicator.className = 'status-indicator live';
            statusText.textContent = 'Live Market Data';
        } else {
            statusIndicator.className = 'status-indicator offline';
            statusText.textContent = 'Offline - Data Delayed';
        }
    } catch (error) {
        statusIndicator.className = 'status-indicator error';
        statusText.textContent = 'Connection Error';
    }
}

// Update status every 30 seconds
setInterval(updateMarketStatus, 30000);
updateMarketStatus(); // Initial check

    // --- Google-like Ngram Search Implementation ---
    const initializeNgramSearch = () => {
        // Create suggestions container with Google-like styling
        suggestionsContainer = document.createElement('div');
        suggestionsContainer.className = 'suggestions-container google-style';
        document.querySelector('.search-card').appendChild(suggestionsContainer);

        // Event listeners for search
        tickerInput.addEventListener('input', handleSearchInput);
        tickerInput.addEventListener('focus', handleSearchInput);
        tickerInput.addEventListener('blur', () => {
            setTimeout(() => {
                hideSuggestions();
            }, 150);
        });

        // Enhanced keyboard navigation
        tickerInput.addEventListener('keydown', handleKeyboardNavigation);
        
        // Click outside to close
        document.addEventListener('click', (e) => {
            if (!tickerInput.contains(e.target) && !suggestionsContainer.contains(e.target)) {
                hideSuggestions();
            }
        });

        // Test search endpoint on initialization
        setTimeout(() => {
            testSearchEndpoint();
        }, 1000);
    };

    const handleSearchInput = (e) => {
        const query = tickerInput.value.trim();
        
        if (searchTimeout) {
            clearTimeout(searchTimeout);
        }

        if (query.length < 1) {
            hideSuggestions();
            return;
        }

        // Show loading state
        showLoadingSuggestions();

        searchTimeout = setTimeout(() => {
            fetchStockSuggestions(query);
        }, 200);
    };

    const fetchStockSuggestions = async (query) => {
        try {
            console.log(`🔍 Searching for: "${query}"`);
            const response = await fetch(`${SEARCH_API_URL}?q=${encodeURIComponent(query)}`);
            
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }
            
            const suggestions = await response.json();
            console.log(`📊 Search results for "${query}":`, suggestions);
            
            currentSuggestions = suggestions;
            displayGoogleStyleSuggestions(suggestions, query);
            
        } catch (error) {
            console.error('❌ Error fetching suggestions:', error);
            showErrorSuggestions();
        }
    };

    const displayGoogleStyleSuggestions = (suggestions, query) => {
        if (!suggestions || suggestions.length === 0) {
            console.log(`❌ No results found for: "${query}"`);
            showNoResultsSuggestions(query);
            return;
        }

        console.log(`✅ Displaying ${suggestions.length} suggestions for: "${query}"`);
        
        const suggestionsHTML = `
            <div class="suggestions-header">
                <span class="suggestions-title">Stocks & Companies</span>
            </div>
            <div class="suggestions-list">
                ${suggestions.map((stock, index) => `
                    <div class="suggestion-item ${index === 0 ? 'first-suggestion' : ''}" data-index="${index}">
                        <div class="suggestion-icon">
                            <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                                <path d="M12 2C13.1 2 14 2.9 14 4C14 5.1 13.1 6 12 6C10.9 6 10 5.1 10 4C10 2.9 10.9 2 12 2ZM21 9V7L15 1H5C3.9 1 3 1.9 3 3V19C3 20.1 3.9 21 5 21H19C20.1 21 21 20.1 21 19V9ZM19 9H14V4L19 9Z" fill="#4285F4"/>
                            </svg>
                        </div>
                        <div class="suggestion-content">
                            <div class="suggestion-ticker">${stock.ticker}</div>
                            <div class="suggestion-name">${stock.company_name}</div>
                        </div>
                        <div class="suggestion-arrow">
                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
                                <path d="M8.59 16.59L13.17 12 8.59 7.41 10 6l6 6-6 6-1.41-1.41z" fill="#5f6368"/>
                            </svg>
                        </div>
                    </div>
                `).join('')}
            </div>
            <div class="suggestions-footer">
                <span class="suggestions-hint">Press Enter to select, ↑↓ to navigate</span>
            </div>
        `;

        suggestionsContainer.innerHTML = suggestionsHTML;
        suggestionsContainer.style.display = 'block';
        selectedSuggestionIndex = -1;

        // Add click event listeners to suggestions
        suggestionsContainer.querySelectorAll('.suggestion-item').forEach(item => {
            item.addEventListener('click', () => {
                const index = parseInt(item.getAttribute('data-index'));
                console.log(`🖱️ Clicked suggestion ${index}:`, currentSuggestions[index]);
                selectSuggestion(index);
            });
            
            item.addEventListener('mouseenter', () => {
                clearSelection();
                selectedSuggestionIndex = parseInt(item.getAttribute('data-index'));
                item.classList.add('selected');
            });
        });
    };

    const showLoadingSuggestions = () => {
        suggestionsContainer.innerHTML = `
            <div class="suggestion-item loading">
                <div class="suggestion-icon">
                    <div class="loading-spinner"></div>
                </div>
                <div class="suggestion-content">
                    <div class="suggestion-ticker">Searching...</div>
                    <div class="suggestion-name">Finding matching stocks</div>
                </div>
            </div>
        `;
        suggestionsContainer.style.display = 'block';
    };

    const showNoResultsSuggestions = (query) => {
        suggestionsContainer.innerHTML = `
            <div class="suggestion-item no-results">
                <div class="suggestion-icon">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                        <path d="M15.5 14h-.79l-.28-.27C15.41 12.59 16 11.11 16 9.5 16 5.91 13.09 3 9.5 3S3 5.91 3 9.5 5.91 16 9.5 16c1.61 0 3.09-.59 4.23-1.57l.27.28v.79l5 4.99L20.49 19l-4.99-5zm-6 0C7.01 14 5 11.99 5 9.5S7.01 5 9.5 5 14 7.01 14 9.5 11.99 14 9.5 14z" fill="#5f6368"/>
                    </svg>
                </div>
                <div class="suggestion-content">
                    <div class="suggestion-ticker">No results found</div>
                    <div class="suggestion-name">Try different keywords</div>
                </div>
            </div>
        `;
        suggestionsContainer.style.display = 'block';
    };

    const showErrorSuggestions = () => {
        suggestionsContainer.innerHTML = `
            <div class="suggestion-item error">
                <div class="suggestion-icon">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                        <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-2h2v2zm0-4h-2V7h2v6z" fill="#ea4335"/>
                    </svg>
                </div>
                <div class="suggestion-content">
                    <div class="suggestion-ticker">Search unavailable</div>
                    <div class="suggestion-name">Please try again later</div>
                </div>
            </div>
        `;
        suggestionsContainer.style.display = 'block';
    };

    const hideSuggestions = () => {
        if (suggestionsContainer) {
            suggestionsContainer.style.display = 'none';
            selectedSuggestionIndex = -1;
        }
    };

    const clearSelection = () => {
        suggestionsContainer.querySelectorAll('.suggestion-item').forEach(item => {
            item.classList.remove('selected');
        });
    };

    const handleKeyboardNavigation = (e) => {
        if (!suggestionsContainer || suggestionsContainer.style.display === 'none') {
            return;
        }

        const items = suggestionsContainer.querySelectorAll('.suggestion-item:not(.loading):not(.no-results):not(.error)');
        if (items.length === 0) return;

        switch (e.key) {
            case 'ArrowDown':
                e.preventDefault();
                selectedSuggestionIndex = (selectedSuggestionIndex + 1) % items.length;
                clearSelection();
                items[selectedSuggestionIndex].classList.add('selected');
                items[selectedSuggestionIndex].scrollIntoView({ block: 'nearest' });
                break;
            case 'ArrowUp':
                e.preventDefault();
                selectedSuggestionIndex = selectedSuggestionIndex <= 0 ? items.length - 1 : selectedSuggestionIndex - 1;
                clearSelection();
                items[selectedSuggestionIndex].classList.add('selected');
                items[selectedSuggestionIndex].scrollIntoView({ block: 'nearest' });
                break;
            case 'Enter':
                e.preventDefault();
                if (selectedSuggestionIndex >= 0 && selectedSuggestionIndex < items.length) {
                    selectSuggestion(selectedSuggestionIndex);
                } else if (items.length > 0) {
                    // Select first suggestion if none selected
                    selectSuggestion(0);
                }
                break;
            case 'Escape':
                hideSuggestions();
                tickerInput.focus();
                break;
            case 'Tab':
                if (selectedSuggestionIndex >= 0 && selectedSuggestionIndex < items.length) {
                    e.preventDefault();
                    selectSuggestion(selectedSuggestionIndex);
                }
                break;
        }
    };

    const selectSuggestion = (index) => {
        if (currentSuggestions[index]) {
            const selectedStock = currentSuggestions[index];
            tickerInput.value = selectedStock.ticker;
            hideSuggestions();
            tickerInput.focus();
            
            // Add visual feedback
            tickerInput.style.borderColor = '#4285F4';
            setTimeout(() => {
                tickerInput.style.borderColor = '';
            }, 1000);
            
            console.log('✅ Selected stock:', selectedStock);
        }
    };

    // --- Search Endpoint Testing ---
    const testSearchEndpoint = async () => {
        console.log('🧪 Testing search endpoint...');
        try {
            const testQueries = ['app', 'tes', 'rel', 'tcs', 'inf'];
            for (const query of testQueries) {
                const response = await fetch(`${SEARCH_API_URL}?q=${query}`);
                if (response.ok) {
                    const results = await response.json();
                    console.log(`✅ Test query "${query}":`, results);
                } else {
                    console.error(`❌ Test query "${query}" failed:`, response.status);
                }
            }
        } catch (error) {
            console.error('❌ Search endpoint test failed:', error);
        }
    };

    // --- Single Stock Prediction Logic ---
    const handlePrediction = async () => {
        const ticker = tickerInput.value.trim().toUpperCase();
        const startDate = startDateInput.value;
        const endDate = endDateInput.value;

        if (!ticker) {
            alert("Please enter a stock ticker.");
            return;
        }
        if (!startDate || !endDate) {
            alert("Please select a valid start and end date.");
            return;
        }

        // Check server health first
        const isHealthy = await checkServerHealth();
        if (!isHealthy) {
            alert("Server is currently unavailable. Please try again later.");
            return;
        }

        // Show loading state
        predictBtn.classList.add('loading');
        resultsContainer.innerHTML = '<div class="loader"></div>';

        try {
            const response = await fetch(PREDICT_API_URL, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    ticker: ticker,
                    start_date: startDate,
                    end_date: endDate
                })
            });

            const data = await response.json();
            resultsContainer.innerHTML = ''; 

            if (response.status !== 200) {
                throw new Error(data.error || 'Something went wrong');
            }
            
            displayResults(data);

        } catch (error) {
            resultsContainer.innerHTML = `<div class="error-message">Error: ${error.message}</div>`;
        } finally {
            predictBtn.classList.remove('loading');
        }
    };

    const displayResults = (data) => {
        const performanceCard = createPerformanceCard(data);
        const priceCard = createPriceCard(data);
        const earningsCard = createEarningsCard(data);
        const technicalCard = createTechnicalCard(data);
        const headlinesCard = createHeadlinesCard(data);
        const trendCard = createTrendAnalysisCard(data.trendAnalysis);
        const chartsCard = createChartsCard();
        const newsCard = createNewsCard(data);
        
        resultsContainer.innerHTML = `
            <div class="results-grid">
                ${performanceCard}
                ${priceCard}
                ${earningsCard}
                ${technicalCard}
                ${headlinesCard}
                ${trendCard}
                ${chartsCard}
                ${newsCard}
            </div>
        `;

        createCandlestickChart(data.chartData);
        createIndicatorChart(data.chartData);
    };

    // --- Card Creation Functions ---

    const createPerformanceCard = (data) => {
        const perf = data.performanceData;
        
        if (!perf) {
            return `
                <div class="card performance-card">
                    <h3>Performance Overview: ${tickerInput.value.trim().toUpperCase()}</h3>
                    <div class="error-message" style="margin: 20px 0;">
                        Performance data not available for this stock.
                    </div>
                </div>
            `;
        }

        return `
            <div class="card performance-card">
                <h3>Performance Overview: ${tickerInput.value.trim().toUpperCase()}</h3>
                <div class="performance-grid">
                    <div class="performance-item">
                        <div class="performance-value">${perf.ytd_return !== null ? `${perf.ytd_return}%` : 'N/A'}</div>
                        <div class="performance-label">YTD Return</div>
                    </div>
                    <div class="performance-item">
                        <div class="performance-value">${perf.one_year_return !== null ? `${perf.one_year_return}%` : 'N/A'}</div>
                        <div class="performance-label">1-Year Return</div>
                    </div>
                    <div class="performance-item">
                        <div class="performance-value">${perf.three_year_return !== null ? `${perf.three_year_return}%` : 'N/A'}</div>
                        <div class="performance-label">3-Year Return</div>
                    </div>
                    <div class="performance-item">
                        <div class="performance-value">${perf.five_year_return !== null ? `${perf.five_year_return}%` : 'N/A'}</div>
                        <div class="performance-label">5-Year Return</div>
                    </div>
                </div>
                <div style="margin-top: 16px; display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; font-size: 0.9em;">
                    <div>P/E Ratio: <strong>${perf.pe_ratio || 'N/A'}</strong></div>
                    <div>EPS: <strong>${perf.eps ? `${perf.eps}` : 'N/A'}</strong></div>
                    <div>Market Cap: <strong>${formatMarketCap(perf.market_cap)}</strong></div>
                    <div>Revenue Growth: <strong>${perf.revenue_growth ? `${perf.revenue_growth}%` : 'N/A'}</strong></div>
                    <div>Profit Margin: <strong>${perf.profit_margins ? `${perf.profit_margins}%` : 'N/A'}</strong></div>
                    <div>Dividend Yield: <strong>${perf.dividend_yield ? `${perf.dividend_yield}%` : 'N/A'}</strong></div>
                    <div>Beta: <strong>${perf.beta || 'N/A'}</strong></div>
                    <div>Volume: <strong>${formatNumber(perf.volume)}</strong></div>
                </div>
            </div>
        `;
    };

    const createPriceCard = (data) => `
        <div class="card price-card">
            <h3>Price Prediction</h3>
            <div class="price-display">
                <div class="price-item">
                    <div class="price-label">Current Price</div>
                    <div class="price-value">${data.currentPrice}</div>
                </div>
                <div class="price-item">
                    <div class="price-label">Predicted Closing Price</div>
                    <div class="price-value">${data.predictedPrice}</div>
                </div>
            </div>
        </div>
    `;

    const createEarningsCard = (data) => {
        if (!data.earningsData || data.earningsData.length === 0) {
            return `
                <div class="card earnings-card">
                    <h3>Quarterly Earnings</h3>
                    <div class="error-message" style="margin: 20px 0;">
                        Earnings data not available for this stock.
                    </div>
                </div>
            `;
        }
        
        const earningsRows = data.earningsData.map(earning => `
            <tr>
                <td>${earning.quarter}</td>
                <td>${earning.revenue ? `${formatNumber(earning.revenue)}` : 'N/A'}</td>
                <td>${earning.net_income ? `${formatNumber(earning.net_income)}` : earning.earnings ? `${formatNumber(earning.earnings)}` : 'N/A'}</td>
            </tr>
        `).join('');
        
        return `
            <div class="card earnings-card">
                <h3>Quarterly Earnings</h3>
                <table class="earnings-table">
                    <thead>
                        <tr>
                            <th>Quarter</th>
                            <th>Revenue</th>
                            <th>Net Income</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${earningsRows}
                    </tbody>
                </table>
            </div>
        `;
    };

    const createTechnicalCard = (data) => {
        const tech = data.technicalAnalysis;
        return `
            <div class="card technical-card">
                <h3>Technical Indicators</h3>
                <div class="technical-grid">
                    <div class="tech-item">
                        <span class="tech-label">20-Day SMA</span>
                        <span class="tech-value">${tech.SMA20}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">50-Day SMA</span>
                        <span class="tech-value">${tech.SMA50}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">200-Day SMA</span>
                        <span class="tech-value">${tech.SMA200}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">RSI (14)</span>
                        <span class="tech-value">${tech.RSI14}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">MACD</span>
                        <span class="tech-value">${tech.MACD}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">MACD Signal</span>
                        <span class="tech-value">${tech.MACD_Signal}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">Bollinger Upper</span>
                        <span class="tech-value">${tech.BB_Upper}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">Bollinger Lower</span>
                        <span class="tech-value">${tech.BB_Lower}</span>
                    </div>
                </div>
            </div>
        `;
    };

    const createHeadlinesCard = (data) => {
        const headlines = data.sentiment.headlines.map(h => `<li>${h}</li>`).join('');
        
        return `
            <div class="card headlines-card">
                <h3>Recent Headlines</h3>
                <ul class="headlines-list">${headlines}</ul>
            </div>
        `;
    };

    const createTrendAnalysisCard = (trendData) => {
        if (!trendData) {
            return `<div class="card trend-card neutral"><h3>Trend Analysis</h3><p>No significant long-term trend (Golden/Death Cross) detected in the selected date range.</p></div>`;
        }
        const trendClass = trendData.type === 'Golden Cross' ? 'bullish' : 'bearish';
        return `
            <div class="card trend-card ${trendClass}">
                <h3>Trend Analysis</h3>
                <p><strong>${trendData.type}</strong> occurred on <strong>${trendData.date}</strong>.</p>
                <p>${trendClass === 'bullish' ? 'This is generally considered a long-term bullish signal.' : 'This is generally considered a long-term bearish signal.'}</p>
            </div>
        `;
    };

    const createChartsCard = () => `
        <div class="card charts-card">
            <div class="chart-container">
                <h3>Price & Volume</h3>
                <canvas id="priceChart"></canvas>
            </div>
            <div class="chart-container">
                <h3>Technical Indicators (MACD & RSI)</h3>
                <canvas id="indicatorChart"></canvas>
            </div>
        </div>
    `;

    const createNewsCard = (data) => {
        const headlines = data.sentiment.headlines.map(h => `<li>${h}</li>`).join('');
        const entities = data.keyEntities.map(e => `<span class="entity-tag">${e}</span>`).join('');
        const topics = data.newsTopics.map(t => `<span class="topic-tag">${t}</span>`).join('');
        
        const sentimentClass = data.sentiment.score > 0.1 ? 'positive' : data.sentiment.score < -0.1 ? 'negative' : 'neutral';
        
        const articleSummaries = createArticleSummariesView(data.sentiment.articleSummaries);

        return `
            <div class="card news-card">
                <div class="news-header">
                    <h3>News Analysis</h3>
                    <div class="sentiment-badge ${sentimentClass}">
                        Sentiment: ${data.sentiment.score > 0 ? '+' : ''}${data.sentiment.score}
                    </div>
                </div>
                
                <div class="nlp-details">
                    <div class="nlp-section">
                        <strong>Key Entities</strong>
                        <div class="tag-container">${entities || 'None found'}</div>
                    </div>
                    <div class="nlp-section">
                        <strong>Main Topics</strong>
                        <div class="tag-container">${topics || 'None found'}</div>
                    </div>
                </div>
                
                ${articleSummaries}
            </div>
        `;
    };

    const createArticleSummariesView = (articleSummaries) => {
        if (!articleSummaries || articleSummaries.length === 0) {
            return `
                <div class="article-summaries-section">
                    <h4>Article Summaries</h4>
                    <p>No detailed article summaries available.</p>
                </div>
            `;
        }

        const articlesHTML = articleSummaries.map(article => `
            <div class="article-summary-item">
                <div class="article-header">
                    <h5 class="article-title">${article.title}</h5>
                    <div class="article-meta">
                        <span class="article-source">${article.source}</span>
                        <span class="article-date">${formatDate(article.published_at)}</span>
                    </div>
                </div>
                <div class="article-summary-content">
                    ${formatBulletPoints(article.summary)}
                </div>
                ${article.url ? `<a href="${article.url}" target="_blank" class="article-link">Read full article</a>` : ''}
            </div>
        `).join('');

        return `
            <div class="article-summaries-section">
                <h4>Detailed Article Summaries</h4>
                <div class="article-summaries-container">
                    ${articlesHTML}
                </div>
            </div>
        `;
    };

    // --- Helper Functions ---

    const formatBulletPoints = (summaryText) => {
        if (!summaryText) return '<p>No summary available.</p>';
        
        // Split by newlines and remove empty lines
        const lines = summaryText.split('\n').filter(line => line.trim());
        
        // Remove any existing bullet points and create clean paragraphs
        const cleanLines = lines.map(line => {
            // Remove bullet points and extra whitespace
            return line.replace(/^•\s*/, '').trim();
        }).filter(line => line.length > 0);
        
        // Create clean paragraphs
        return cleanLines.map(line => `
            <div class="bullet-point">${line}</div>
        `).join('');
    };

    const formatDate = (dateString) => {
        if (!dateString) return '';
        try {
            const date = new Date(dateString);
            return date.toLocaleDateString('en-US', {
                year: 'numeric',
                month: 'short',
                day: 'numeric'
            });
        } catch (e) {
            return dateString;
        }
    };

    const formatMarketCap = (marketCap) => {
        if (!marketCap) return 'N/A';
        if (marketCap >= 1e12) return `${(marketCap / 1e12).toFixed(2)}T`;
        if (marketCap >= 1e9) return `${(marketCap / 1e9).toFixed(2)}B`;
        if (marketCap >= 1e6) return `${(marketCap / 1e6).toFixed(2)}M`;
        return `${marketCap}`;
    };

    const formatNumber = (num) => {
        if (!num) return '0';
        if (num >= 1e9) return (num / 1e9).toFixed(1) + 'B';
        if (num >= 1e6) return (num / 1e6).toFixed(1) + 'M';
        if (num >= 1e3) return (num / 1e3).toFixed(1) + 'K';
        return num.toString();
    };

    // --- Chart Creation Functions ---

    const createCandlestickChart = (chartData) => {
        if (priceChartInstance) priceChartInstance.destroy();
        const ctx = document.getElementById('priceChart').getContext('2d');
        
        const ohlcData = chartData.ohlc.map((d, i) => ({
            x: new Date(chartData.labels[i]).valueOf(),
            o: d.Open, h: d.High, l: d.Low, c: d.Close
        }));

        const volumeData = chartData.labels.map((label, index) => ({
             x: new Date(label).valueOf(), y: chartData.volume[index] 
        }));

        priceChartInstance = new Chart(ctx, {
            type: 'candlestick',
            data: {
                datasets: [{
                    label: 'Stock Price (OHLC)',
                    data: ohlcData,
                    color: {
                        up: '#5CB85C',
                        down: '#D84C4C',
                        unchanged: '#7E57C2'
                    }
                }, {
                    type: 'line',
                    label: '50-Day SMA',
                    data: chartData.labels.map((l, i) => ({ x: new Date(l).valueOf(), y: chartData.sma50[i] })),
                    borderColor: '#285A9C',
                    borderWidth: 2,
                    pointRadius: 0
                }, {
                    type: 'line',
                    label: '200-Day SMA',
                    data: chartData.labels.map((l, i) => ({ x: new Date(l).valueOf(), y: chartData.sma200[i] })),
                    borderColor: '#F5B941',
                    borderWidth: 2,
                    pointRadius: 0
                }, {
                    type: 'bar',
                    label: 'Volume',
                    data: volumeData,
                    yAxisID: 'y1',
                    backgroundColor: 'rgba(40, 90, 156, 0.2)'
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: {
                        labels: {
                            color: '#4A4A4A'
                        }
                    }
                },
                scales: {
                    x: { 
                        type: 'time', 
                        time: { unit: 'day' },
                        grid: {
                            color: 'rgba(0, 0, 0, 0.1)'
                        },
                        ticks: {
                            color: '#4A4A4A'
                        }
                    },
                    y: { 
                        beginAtZero: false, 
                        position: 'left', 
                        title: {
                            display: true, 
                            text: 'Price',
                            color: '#4A4A4A'
                        },
                        grid: {
                            color: 'rgba(0, 0, 0, 0.1)'
                        },
                        ticks: {
                            color: '#4A4A4A'
                        }
                    },
                    y1: { 
                        beginAtZero: false, 
                        position: 'right', 
                        title: {
                            display: true, 
                            text: 'Volume',
                            color: '#4A4A4A'
                        }, 
                        grid: {
                            drawOnChartArea: false
                        },
                        ticks: {
                            color: '#4A4A4A'
                        }
                    }
                }
            }
        });
    };

    const createIndicatorChart = (chartData) => {
        if (indicatorChartInstance) indicatorChartInstance.destroy();
        const ctx = document.getElementById('indicatorChart').getContext('2d');

        indicatorChartInstance = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: chartData.labels,
                datasets: [
                    {
                        label: 'MACD Histogram',
                        data: chartData.macd_hist,
                        backgroundColor: chartData.macd_hist.map(v => v > 0 ? 'rgba(92, 184, 92, 0.6)' : 'rgba(216, 76, 76, 0.6)'),
                        yAxisID: 'y'
                    },
                    {
                        type: 'line',
                        label: 'MACD Line',
                        data: chartData.macd_line,
                        borderColor: '#285A9C',
                        borderWidth: 2, 
                        pointRadius: 0, 
                        yAxisID: 'y'
                    },
                    {
                        type: 'line',
                        label: 'Signal Line',
                        data: chartData.macd_signal,
                        borderColor: '#F5B941',
                        borderWidth: 2, 
                        pointRadius: 0, 
                        yAxisID: 'y'
                    },
                    {
                        type: 'line',
                        label: 'RSI',
                        data: chartData.rsi,
                        borderColor: '#7E57C2',
                        borderWidth: 2, 
                        pointRadius: 0, 
                        yAxisID: 'y1'
                    }
                ]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: {
                        labels: {
                            color: '#4A4A4A'
                        }
                    }
                },
                scales: {
                    x: { 
                        type: 'time', 
                        time: { unit: 'day' },
                        grid: {
                            color: 'rgba(0, 0, 0, 0.1)'
                        },
                        ticks: {
                            color: '#4A4A4A'
                        }
                    },
                    y: { 
                        position: 'left', 
                        beginAtZero: false, 
                        title: { 
                            display: true, 
                            text: 'MACD',
                            color: '#4A4A4A'
                        },
                        grid: {
                            color: 'rgba(0, 0, 0, 0.1)'
                        },
                        ticks: {
                            color: '#4A4A4A'
                        }
                    },
                    y1: { 
                        position: 'right', 
                        min: 0, 
                        max: 100, 
                        title: { 
                            display: true, 
                            text: 'RSI',
                            color: '#4A4A4A'
                        }, 
                        grid: { 
                            drawOnChartArea: false 
                        },
                        ticks: {
                            color: '#4A4A4A'
                        }
                    }
                }
            }
        });
    };

    // --- Market Movers Logic ---
    const fetchMarketMovers = async () => {
        try {
            const response = await fetch(MOVERS_API_URL);
            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || 'Could not fetch market movers.');
            }
            const data = await response.json();
            
            if (data.error) {
                throw new Error(data.error);
            }
            
            displayMarketMovers(data);
        } catch (error) {
            console.error('Error fetching market movers:', error);
            document.querySelector('.movers-card').innerHTML = `
                <h3>Market Movers</h3>
                <div class="error-message" style="margin: 20px 0;">
                    ${error.message}
                </div>
            `;
        }
    };

    const displayMarketMovers = (data) => {
        const createMoversList = (list, type) => {
            if (!list || list.length === 0) return '<div class="mover-item"><span>Data not available</span></div>';
            
            return list.slice(0, 8).map(stock => `
                <div class="mover-item">
                    <span class="mover-ticker">${stock.ticker}</span>
                    <span class="mover-price">${parseFloat(stock.price).toFixed(2)}</span>
                    <span class="mover-change ${type === 'top_losers' ? 'negative' : 'positive'}">${stock.change_percentage}</span>
                </div>
            `).join('');
        };

        document.getElementById('gainers').innerHTML = createMoversList(data.top_gainers, 'top_gainers');
        document.getElementById('losers').innerHTML = createMoversList(data.top_losers, 'top_losers');
        document.getElementById('actives').innerHTML = createMoversList(data.most_actively_traded, 'most_actively_traded');
    };

    // --- Portfolio Optimization Functionality ---
    const initializePortfolioOptimizer = () => {
        console.log('Initializing portfolio optimizer...');
        
        const optimizeBtn = document.getElementById('optimize-btn');
        const portfolioTickers = document.getElementById('portfolio-tickers');
        const portfolioResults = document.getElementById('portfolio-results');

        if (!optimizeBtn || !portfolioTickers || !portfolioResults) {
            console.error('Portfolio optimization elements not found');
            return;
        }

        // Set up example tickers for user guidance
        portfolioTickers.placeholder = 'e.g., AAPL, MSFT, GOOGL, TSLA, AMZN';
        
        // Add focus event to clear example text
        portfolioTickers.addEventListener('focus', function() {
            if (this.value === 'AAPL, MSFT, GOOGL, TSLA, AMZN') {
                this.value = '';
            }
        });
        
        // Add blur event to show example if empty
        portfolioTickers.addEventListener('blur', function() {
            if (!this.value.trim()) {
                this.placeholder = 'e.g., AAPL, MSFT, GOOGL, TSLA, AMZN';
            }
        });

        // Event listener for optimize button
        optimizeBtn.addEventListener('click', handlePortfolioOptimization);

        // Also allow Enter key in the tickers input
        portfolioTickers.addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                handlePortfolioOptimization();
            }
        });

        console.log('✅ Portfolio optimizer initialized');
    };

    const handlePortfolioOptimization = async () => {
        const optimizeBtn = document.getElementById('optimize-btn');
        const portfolioTickers = document.getElementById('portfolio-tickers');
        const optimizationType = document.getElementById('optimization-type');
        const portfolioResults = document.getElementById('portfolio-results');

        if (!optimizeBtn || !portfolioTickers || !portfolioResults) {
            console.error('Portfolio optimization elements not found');
            return;
        }

        const tickersInput = portfolioTickers.value.trim();
        
        if (!tickersInput) {
            portfolioResults.innerHTML = '<div class="error-message">Please enter at least one ticker symbol.</div>';
            return;
        }

        // Parse tickers (comma separated, remove spaces, convert to uppercase)
        const tickers = tickersInput.split(',')
            .map(ticker => ticker.trim().toUpperCase())
            .filter(ticker => ticker.length > 0);

        if (tickers.length === 0) {
            portfolioResults.innerHTML = '<div class="error-message">Please enter valid ticker symbols.</div>';
            return;
        }

        if (tickers.length === 1) {
            portfolioResults.innerHTML = '<div class="error-message">Please enter at least 2 tickers for portfolio optimization.</div>';
            return;
        }

        // Show loading state
        optimizeBtn.classList.add('loading');
        portfolioResults.innerHTML = '<div class="loader" style="margin: 20px auto;"></div>';

        try {
            console.log('Sending portfolio optimization request:', { 
                tickers: tickers, 
                optimization_type: optimizationType.value 
            });

            const response = await fetch(PORTFOLIO_API_URL, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    tickers: tickers,
                    optimization_type: optimizationType.value
                })
            });

            const data = await response.json();
            console.log('Portfolio optimization response:', data);

            if (!response.ok) {
                throw new Error(data.error || 'Portfolio optimization failed');
            }

            if (data.error) {
                throw new Error(data.error);
            }

            displayPortfolioResults(data);

        } catch (error) {
            console.error('Portfolio optimization error:', error);
            portfolioResults.innerHTML = `
                <div class="error-message">
                    Portfolio Optimization Failed: ${error.message}
                </div>
            `;
        } finally {
            optimizeBtn.classList.remove('loading');
        }
    };

    const displayPortfolioResults = (portfolio) => {
        const portfolioResults = document.getElementById('portfolio-results');
        
        if (!portfolioResults) return;

        // Create weights HTML
        const weightsHTML = Object.entries(portfolio.weights || {})
            .map(([ticker, weight]) => `
                <div class="weight-item">
                    <span class="weight-ticker">${ticker}</span>
                    <span class="weight-value">${(weight * 100).toFixed(2)}%</span>
                </div>
            `).join('');

        // Create individual metrics HTML
        const individualMetricsHTML = Object.entries(portfolio.individual_metrics || {})
            .map(([ticker, metrics]) => `
                <div class="metric-row">
                    <span class="metric-label">${ticker} Return</span>
                    <span class="metric-value">${(metrics.return * 100).toFixed(2)}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">${ticker} Volatility</span>
                    <span class="metric-value">${(metrics.volatility * 100).toFixed(2)}%</span>
                </div>
            `).join('');

        // Show failed tickers if any
        const failedTickersHTML = portfolio.failed_tickers && portfolio.failed_tickers.length > 0 ? 
            `<div class="warning-message" style="background: #fff3cd; color: #856404; padding: 10px; border-radius: 4px; margin: 10px 0;">
                <strong>Note:</strong> Could not fetch data for: ${portfolio.failed_tickers.join(', ')}
            </div>` : '';

        portfolioResults.innerHTML = `
            <div class="portfolio-results-content">
                ${failedTickersHTML}
                
                <h4>Optimized Portfolio Weights</h4>
                <div class="portfolio-weights">
                    ${weightsHTML}
                </div>
                
                <div class="portfolio-metrics">
                    <h4>Portfolio Performance</h4>
                    <div class="metric-row">
                        <span class="metric-label">Expected Return</span>
                        <span class="metric-value">${(portfolio.metrics.expected_return * 100).toFixed(2)}%</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Portfolio Volatility</span>
                        <span class="metric-value">${(portfolio.metrics.volatility * 100).toFixed(2)}%</span>
                    </div>
                    <div class="metric-row">
                        <span class="metric-label">Sharpe Ratio</span>
                        <span class="metric-value">${portfolio.metrics.sharpe_ratio}</span>
                    </div>
                </div>
                
                <div class="individual-metrics">
                    <h4>Individual Stock Metrics</h4>
                    ${individualMetricsHTML}
                </div>
                
                <div class="optimization-info">
                    <p><strong>Optimization Type:</strong> ${document.getElementById('optimization-type').value === 'sharpe' ? 'Maximize Sharpe Ratio' : 'Minimize Volatility'}</p>
                    <p><strong>Number of Assets:</strong> ${portfolio.tickers.length}</p>
                    <p><strong>Risk-Free Rate:</strong> 2%</p>
                </div>
            </div>
        `;
    };

    // --- Advanced Analysis ---
    document.getElementById('advanced-predict-btn').addEventListener('click', handleAdvancedAnalysis);

    async function handleAdvancedAnalysis() {
        const ticker = tickerInput.value.trim().toUpperCase();
        const startDate = startDateInput.value;
        const endDate = endDateInput.value;

        if (!ticker) {
            alert("Please enter a stock ticker.");
            return;
        }
        if (!startDate || !endDate) {
            alert("Please select a valid start and end date.");
            return;
        }

        const advancedBtn = document.getElementById('advanced-predict-btn');
        
        // Show loading state
        advancedBtn.classList.add('loading');
        resultsContainer.innerHTML = '<div class="loader"></div>';

        try {
            const response = await fetch(ADVANCED_ANALYSIS_URL, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    ticker: ticker,
                    start_date: startDate,
                    end_date: endDate
                })
            });

            const data = await response.json();
            resultsContainer.innerHTML = '';

            if (response.status !== 200) {
                throw new Error(data.error || 'Advanced analysis failed');
            }
            
            displayAdvancedResults(data);

        } catch (error) {
            resultsContainer.innerHTML = `<div class="error-message">Advanced Analysis Error: ${error.message}</div>`;
        } finally {
            advancedBtn.classList.remove('loading');
        }
    }

    function displayAdvancedResults(data) {
    // Create enhanced UI for advanced analysis - only show advanced cards
    const advancedResultsHTML = `
        <div class="advanced-results-container">
            ${createAdvancedUncertaintyCard(data.advancedAnalysis.uncertainty, data.currentPrice, data.predictedPrice)}
            ${createModelComparisonCard(data.advancedAnalysis.modelComparison)}
            ${createAdvancedTechnicalCard(data.advancedAnalysis.advancedTechnical)}
            ${createRiskMetricsCard(data.advancedAnalysis.riskMetrics)}
            ${createScenarioAnalysisCard(data.advancedAnalysis.scenarioAnalysis)}
            ${createPortfolioImpactCard(data.advancedAnalysis.portfolioImpact)}
            ${createChartsCard()}
            ${createNewsCard(data)}
        </div>
    `;

    resultsContainer.innerHTML = advancedResultsHTML;
    createCandlestickChart(data.chartData);
    createIndicatorChart(data.chartData);
}

    // Advanced Analysis Card Creation Functions
    function createAdvancedUncertaintyCard(uncertainty, currentPrice, predictedPrice) {
        return `
            <div class="card uncertainty-card">
                <h3>🔄 Uncertainty Analysis</h3>
                <div class="confidence-interval">
                    <div class="interval-label">95% Confidence Interval</div>
                    <div class="interval-range">${uncertainty.confidence_interval[0]} - ${uncertainty.confidence_interval[1]}</div>
                    <div class="interval-label">Current: ${currentPrice} | Predicted: ${predictedPrice}</div>
                </div>
                <div class="uncertainty-metrics">
                    <div class="uncertainty-metric">
                        <div class="metric-title">Volatility</div>
                        <div class="metric-number">${uncertainty.volatility}%</div>
                    </div>
                    <div class="uncertainty-metric">
                        <div class="metric-title">Confidence</div>
                        <div class="metric-number">${uncertainty.prediction_confidence}%</div>
                    </div>
                    <div class="uncertainty-metric">
                        <div class="metric-title">Risk Level</div>
                        <div class="metric-number ${uncertainty.risk_level.toLowerCase()}">${uncertainty.risk_level}</div>
                    </div>
                </div>
            </div>
        `;
    }

    function createModelComparisonCard(modelComparison) {
    const modelPredictions = Object.entries(modelComparison.model_predictions || {})
        .map(([model, price]) => `<div class="model-prediction-item">
            <span class="model-name">${model}</span>
            <span class="model-price">${price}</span>
        </div>`).join('');
    
    return `
        <div class="card model-comparison-card">
            <h3>Technical Indicators</h3>
            <div class="model-predictions">
                ${modelPredictions}
            </div>
        </div>
    `;
}

    function createRiskMetricsCard(riskMetrics) {
        return `
            <div class="card risk-metrics-card">
                <h3>📊 Risk Assessment</h3>
                <div class="risk-grid">
                    <div class="risk-item">
                        <span class="risk-label">Value at Risk (95%)</span>
                        <span class="risk-value ${riskMetrics.value_at_risk_95 < -5 ? 'high-risk' : 'low-risk'}">${riskMetrics.value_at_risk_95}%</span>
                    </div>
                    <div class="risk-item">
                        <span class="risk-label">Beta</span>
                        <span class="risk-value">${riskMetrics.beta}</span>
                    </div>
                    <div class="risk-item">
                        <span class="risk-label">Sharpe Ratio</span>
                        <span class="risk-value ${riskMetrics.sharpe_ratio > 1 ? 'good' : riskMetrics.sharpe_ratio > 0 ? 'neutral' : 'poor'}">${riskMetrics.sharpe_ratio}</span>
                    </div>
                    <div class="risk-item">
                        <span class="risk-label">Max Drawdown</span>
                        <span class="risk-value">${riskMetrics.max_drawdown}%</span>
                    </div>
                    <div class="risk-item">
                        <span class="risk-label">Annual Volatility</span>
                        <span class="risk-value">${riskMetrics.volatility_annual}%</span>
                    </div>
                </div>
            </div>
        `;
    }

    function createScenarioAnalysisCard(scenarioAnalysis) {
        const scenarios = Object.entries(scenarioAnalysis || {})
            .map(([scenario, data]) => `
                <div class="scenario-item ${scenario}">
                    <div class="scenario-header">
                        <span class="scenario-name">${scenario.replace('_', ' ').toUpperCase()}</span>
                        <span class="scenario-probability">${data.probability}</span>
                    </div>
                    <div class="scenario-price">${data.price_target}</div>
                    <div class="scenario-drivers">${data.drivers}</div>
                </div>
            `).join('');
        
        return `
            <div class="card scenario-card">
                <h3>🎯 Scenario Analysis</h3>
                <div class="scenarios-container">
                    ${scenarios}
                </div>
            </div>
        `;
    }

    function createPortfolioImpactCard(portfolioImpact) {
        return `
            <div class="card portfolio-impact-card">
                <h3>📈 Portfolio Impact</h3>
                <div class="impact-grid">
                    <div class="impact-item">
                        <span class="impact-label">Beta Impact</span>
                        <span class="impact-value">${portfolioImpact.portfolio_beta_impact}</span>
                    </div>
                    <div class="impact-item">
                        <span class="impact-label">Market Correlation</span>
                        <span class="impact-value ${portfolioImpact.market_correlation.toLowerCase()}">${portfolioImpact.market_correlation}</span>
                    </div>
                    <div class="impact-item">
                        <span class="impact-label">Size Category</span>
                        <span class="impact-value">${portfolioImpact.size_category}</span>
                    </div>
                    <div class="impact-item">
                        <span class="impact-label">Diversification</span>
                        <span class="impact-value ${portfolioImpact.diversification_benefit.toLowerCase()}">${portfolioImpact.diversification_benefit}</span>
                    </div>
                    <div class="impact-item">
                        <span class="impact-label">Recommended  <br> Allocation</span>
                        <span class="impact-value allocation">${portfolioImpact.recommended_allocation}</span>
                    </div>
                </div>
            </div>
        `;
    }

    function createAdvancedTechnicalCard(advancedTechnical) {
        return `
            <div class="card advanced-technical-card">
                <h3>⚡ Advanced Technical Indicators</h3>
                <div class="advanced-tech-grid">
                    <div class="tech-item">
                        <span class="tech-label">ATR (Volatility)</span>
                        <span class="tech-value">${advancedTechnical.atr}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">Stochastic %K</span>
                        <span class="tech-value ${advancedTechnical.stochastic_oscillator > 80 ? 'overbought' : advancedTechnical.stochastic_oscillator < 20 ? 'oversold' : ''}">${advancedTechnical.stochastic_oscillator}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">20-Day Momentum</span>
                        <span class="tech-value ${advancedTechnical.price_momentum_20d > 0 ? 'positive' : 'negative'}">${advancedTechnical.price_momentum_20d}%</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">Support Level</span>
                        <span class="tech-value">${advancedTechnical.support_level}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">Resistance Level</span>
                        <span class="tech-value">${advancedTechnical.resistance_level}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">Volume Trend</span>
                        <span class="tech-value ${advancedTechnical.volume_trend.toLowerCase()}">${advancedTechnical.volume_trend}</span>
                    </div>
                </div>
            </div>
        `;
    }

    // --- Event Listeners & Initializer ---
    predictBtn.addEventListener('click', handlePrediction);
    tickerInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter' && suggestionsContainer.style.display === 'none') {
            handlePrediction();
        }
    });

    // Initialize market movers tabs
    moverTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            // Remove active class from all tabs
            moverTabs.forEach(t => t.classList.remove('active'));
            // Add active class to clicked tab
            tab.classList.add('active');
            
            // Show corresponding content
            const tabId = tab.getAttribute('data-tab');
            document.querySelectorAll('.movers-list').forEach(list => {
                list.classList.remove('active');
            });
            document.getElementById(tabId).classList.add('active');
        });
    });
// --- Model Performance Functions ---
// Enhanced model performance with error handling
// async function fetchModelPerformance() {
//     const refreshBtn = document.getElementById('refresh-models');
//     const modelMetrics = document.getElementById('model-metrics');
    
//     try {
//         refreshBtn.classList.add('loading');
        
//         const response = await fetch(MODEL_PERFORMANCE_URL);
        
//         if (!response.ok) {
//             throw new Error(`HTTP ${response.status}: ${await response.text()}`);
//         }
        
//         const data = await response.json();
//         updateModelMetrics(data);
        
//         // Also update MLflow content if modal is open
//         if (mlflowModal.style.display === 'block') {
//             loadMLflowData();
//         }
        
//     } catch (error) {
//         console.error('Model performance error:', error);
//         modelMetrics.innerHTML = `
//             <div class="error-message">
//                 Model metrics unavailable
//                 <br><small>${error.message}</small>
//             </div>
//         `;
//     } finally {
//         refreshBtn.classList.remove('loading');
//     }
// }

// function updateModelMetrics(performanceData) {
//     const modelMetrics = document.getElementById('model-metrics');
    
//     // Determine status color
//     let statusColor = 'neutral';
//     if (performanceData.training_status === 'FINISHED') {
//         statusColor = 'positive';
//     } else if (performanceData.training_status === 'RUNNING') {
//         statusColor = 'warning';
//     } else if (performanceData.training_status === 'FAILED') {
//         statusColor = 'negative';
//     }
    
//     // Format last trained time
//     let lastTrained = 'Never';
//     if (performanceData.last_trained && performanceData.last_trained !== 'Never') {
//         try {
//             const date = new Date(performanceData.last_trained);
//             lastTrained = date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
//         } catch (e) {
//             lastTrained = performanceData.last_trained;
//         }
//     }
    
//     modelMetrics.innerHTML = `
//         <div class="metric-item">
//             <span class="metric-label">Best Model</span>
//             <span class="metric-value">${performanceData.best_model || 'N/A'}</span>
//         </div>
//         <div class="metric-item">
//             <span class="metric-label">Test MAE</span>
//             <span class="metric-value">${performanceData.test_mae || '-'}</span>
//         </div>
//         <div class="metric-item">
//             <span class="metric-label">Train MAE</span>
//             <span class="metric-value">${performanceData.train_mae || '-'}</span>
//         </div>
//         <div class="metric-item">
//             <span class="metric-label">Training Status</span>
//             <span class="metric-value status-${statusColor}">${performanceData.training_status || 'Unknown'}</span>
//         </div>
//         <div class="metric-item">
//             <span class="metric-label">Active Runs</span>
//             <span class="metric-value">${performanceData.active_runs || 0}</span>
//         </div>
//         <div class="metric-item">
//             <span class="metric-label">Last Trained</span>
//             <span class="metric-value">${lastTrained}</span>
//         </div>
//     `;
// }

// Add event listener for the refresh button
// document.getElementById('refresh-models').addEventListener('click', fetchModelPerformance);

    // Initialize everything
    setDefaultDates();
    initializeNgramSearch();
    initializePortfolioOptimizer();
    fetchMarketMovers();
    
    // Initial health check
    checkServerHealth().then(healthy => {
        if (!healthy) {
            console.warn('Server health check failed on startup');
        }
    });

    console.log('✅ StockPredict Pro frontend initialized successfully');
});