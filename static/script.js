/**
 * Personalized Health Recommendations - JavaScript
 * Handles form submission and API calls
 */

// Wait for DOM to load
document.addEventListener('DOMContentLoaded', function() {
    
    // Get form element
    const form = document.getElementById('predictionForm');
    const resultsSection = document.getElementById('resultsSection');
    const loadingOverlay = document.getElementById('loadingOverlay');
    
    // Add form submission event listener
    if (form) {
        form.addEventListener('submit', handleFormSubmit);
    }
    
    /**
     * Handle form submission
     * @param {Event} event - Form submit event
     */
    async function handleFormSubmit(event) {
        event.preventDefault();
        
        // Show loading overlay
        showLoading();
        
        // Get form data
        const formData = {
            Recency: parseFloat(document.getElementById('recency').value),
            Frequency: parseFloat(document.getElementById('frequency').value),
            Monetary: parseFloat(document.getElementById('monetary').value),
            Time: parseFloat(document.getElementById('time').value)
        };
        
        // Validate input
        if (!validateInput(formData)) {
            hideLoading();
            alert('Please enter valid positive numbers for all fields.');
            return;
        }
        
        try {
            // Make API call
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });
            
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            
            const data = await response.json();
            
            // Display results
            displayResults(data);
            
        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred while making the prediction. Please try again.');
        } finally {
            hideLoading();
        }
    }
    
    /**
     * Validate input data
     * @param {Object} data - Form data object
     * @returns {boolean} - Whether input is valid
     */
    function validateInput(data) {
        // Check if all values are numbers and positive
        return (
            !isNaN(data.Recency) && data.Recency >= 0 &&
            !isNaN(data.Frequency) && data.Frequency >= 0 &&
            !isNaN(data.Monetary) && data.Monetary >= 0 &&
            !isNaN(data.Time) && data.Time >= 0
        );
    }
    
    /**
     * Display prediction results
     * @param {Object} data - Prediction data from API
     */
    function displayResults(data) {
        // Show results section
        resultsSection.style.display = 'block';
        
        // Update prediction text
        const predictionText = document.getElementById('predictionText');
        predictionText.textContent = data.prediction;
        
        // Apply color based on prediction
        if (data.prediction === 'Likely to donate') {
            predictionText.style.color = '#2ecc71';
        } else {
            predictionText.style.color = '#e74c3c';
        }
        
        // Update confidence
        const confidenceText = document.getElementById('confidenceText');
        confidenceText.textContent = data.confidence;
        
        // Update confidence bar
        const confidenceFill = document.getElementById('confidenceFill');
        const confidenceValue = parseFloat(data.confidence);
        setTimeout(() => {
            confidenceFill.style.width = confidenceValue + '%';
        }, 100);
        
        // Update recommendation
        const recommendationText = document.getElementById('recommendationText');
        recommendationText.textContent = data.recommendation;
        
        // Update health benefits
        const healthBenefits = document.getElementById('healthBenefits');
        healthBenefits.innerHTML = '';
        data.health_benefits.forEach(benefit => {
            const li = document.createElement('li');
            li.innerHTML = `<i class="fas fa-check-circle"></i> ${benefit}`;
            healthBenefits.appendChild(li);
        });
        
        // Scroll to results
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
    
    /**
     * Show loading overlay
     */
    function showLoading() {
        loadingOverlay.style.display = 'flex';
    }
    
    /**
     * Hide loading overlay
     */
    function hideLoading() {
        loadingOverlay.style.display = 'none';
    }
    
    // Add input validation feedback
    const inputs = document.querySelectorAll('input[type="number"]');
    inputs.forEach(input => {
        input.addEventListener('input', function() {
            if (this.value < 0) {
                this.value = 0;
            }
        });
    });
    
    // Smooth scroll for anchor links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
});
