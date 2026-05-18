document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('search-form');
    const queryInput = document.getElementById('query');
    const filtersToggle = document.getElementById('filters-toggle');
    const filtersPanel = document.getElementById('filters-panel');
    const resultsGrid = document.getElementById('results-grid');
    const loader = document.getElementById('loader');
    const emptyState = document.getElementById('empty-state');
    const resultsMeta = document.getElementById('results-meta');
    
    // AI Mode Elements
    const aiModeToggle = document.getElementById('ai-mode-toggle');
    const chatContainer = document.getElementById('chat-container');
    const chatMessages = document.getElementById('chat-messages');
    
    let isAiMode = false;

    // Toggle AI mode
    aiModeToggle.addEventListener('change', (e) => {
        isAiMode = e.target.checked;
        if (isAiMode) {
            resultsGrid.classList.add('hidden');
            resultsMeta.classList.add('hidden');
            filtersToggle.classList.add('hidden');
            filtersPanel.classList.remove('show');
            emptyState.classList.add('hidden');
            chatContainer.classList.remove('hidden');
            queryInput.placeholder = "Ask the AI Assistant...";
        } else {
            chatContainer.classList.add('hidden');
            resultsGrid.classList.remove('hidden');
            filtersToggle.classList.remove('hidden');
            queryInput.placeholder = "e.g. elegant red floral summer dress...";
        }
    });

    // Toggle filters panel
    filtersToggle.addEventListener('click', () => {
        filtersPanel.classList.toggle('show');
    });

    // Handle form submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const query = queryInput.value.trim();
        if (!query) return;

        // Clear previous results and show loader
        resultsGrid.innerHTML = '';
        resultsMeta.classList.add('hidden');
        emptyState.classList.add('hidden');
        loader.classList.remove('hidden');

        if (isAiMode) {
            // Handle AI Chat Mode
            appendChatMessage("user", query);
            queryInput.value = "";
            loader.classList.remove('hidden');
            
            try {
                const response = await fetch(`${API_BASE}/chat`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: query })
                });
                if (!response.ok) throw new Error('Network response was not ok');
                
                const data = await response.json();
                loader.classList.add('hidden');
                appendChatMessage("system", data.response || "Sorry, I couldn't understand that.");
            } catch (error) {
                console.error(error);
                loader.classList.add('hidden');
                appendChatMessage("system", "⚠️ Error: Could not connect to the API. Is it running?");
            }
        } else {
            // Handle Semantic Search Mode
            const category = document.getElementById('category').value.trim();
            const minPrice = parseFloat(document.getElementById('min-price').value);
            const maxPrice = parseFloat(document.getElementById('max-price').value);
            const topK = parseInt(document.getElementById('top-k').value, 10);

            const payload = { query, top_k: topK };
            let useFilterEndpoint = false;

            if (category) { payload.category = category; useFilterEndpoint = true; }
            if (!isNaN(minPrice) && minPrice > 0) { payload.min_price = minPrice; useFilterEndpoint = true; }
            if (!isNaN(maxPrice) && maxPrice > 0) { payload.max_price = maxPrice; useFilterEndpoint = true; }

            const endpoint = useFilterEndpoint 
                ? `${API_BASE}/search/filter` 
                : `${API_BASE}/search`;

            try {
                const response = await fetch(endpoint, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });

                if (!response.ok) throw new Error('Network response was not ok');
                
                const data = await response.json();
                renderResults(data, query);
            } catch (error) {
                console.error('Error fetching search results:', error);
                loader.classList.add('hidden');
                emptyState.innerHTML = `<h3>⚠️ Error</h3><p>Could not connect to the API. Is it running?</p>`;
                emptyState.classList.remove('hidden');
            }
        }
    });

    function appendChatMessage(sender, text) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${sender}`;
        
        // Basic Markdown conversion for bolding
        let formattedText = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
        formattedText = formattedText.replace(/\n/g, '<br>');
        
        msgDiv.innerHTML = `<strong>${sender === 'user' ? 'You' : 'AI Assistant'}:</strong> ${formattedText}`;
        chatMessages.appendChild(msgDiv);
        chatContainer.scrollTop = chatContainer.scrollHeight;
    }

    function renderResults(results, query) {
        loader.classList.add('hidden');

        if (!results || results.length === 0) {
            emptyState.classList.remove('hidden');
            return;
        }

        // Show metadata
        resultsMeta.innerHTML = `Found <strong>${results.length}</strong> result${results.length > 1 ? 's' : ''} for "<strong>${query}</strong>"`;
        resultsMeta.classList.remove('hidden');

        // Render cards with a staggered delay
        results.forEach((item, index) => {
            const delay = index * 0.05; // 50ms stagger per card
            const priceStr = item.price ? `${item.currency || '₹'} ${parseFloat(item.price).toLocaleString()}` : 'N/A';
            const imageUrl = item.image_url || 'https://images.unsplash.com/photo-1555529771-835f59bfc50c?auto=format&fit=crop&w=400&q=80'; // fallback
            const scorePercent = (item.score * 100).toFixed(1);

            const card = document.createElement('div');
            card.className = 'card';
            card.style.animationDelay = `${delay}s`;

            card.innerHTML = `
                <img src="${imageUrl}" alt="${item.name}" class="card-img" loading="lazy">
                <div class="card-content">
                    <div class="card-meta">
                        <span class="brand">${item.brand || 'Unknown Brand'}</span>
                        <span class="score">${scorePercent}% Match</span>
                    </div>
                    <h3>${item.name || 'Unknown Product'}</h3>
                    <div class="category">${item.category || ''} ${item.sub_category ? `> ${item.sub_category}` : ''}</div>
                    
                    <div class="card-footer">
                        <span class="price">${priceStr}</span>
                        ${item.url ? `<a href="${item.url}" target="_blank" class="view-btn">View ↗</a>` : ''}
                    </div>
                </div>
            `;
            resultsGrid.appendChild(card);
        });
    }
});
