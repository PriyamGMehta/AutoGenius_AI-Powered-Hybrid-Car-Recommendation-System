/**
 * =====================================================================
 * AutoGenius — AI Car Recommendation System
 * Frontend JavaScript: Voice, Dark Mode, 3D Tilt, NLP, Favorites, Compare
 * =====================================================================
 */

document.addEventListener('DOMContentLoaded', () => {
    initSidebar();
    initSliders();
    initStatCounters();
    initFavorites();
    initCompare();
    initFormSubmit();
    animateProgressBars();
    initScoreAnimations();
    initVoiceSearch();
    initDarkMode();
    initNLPTags();
    init3DTilt();
});

/* ─── Sidebar Toggle (Mobile) ─── */
function initSidebar() {
    const sidebar = document.getElementById('sidebar');
    const toggle = document.getElementById('sidebarToggle');
    const close = document.getElementById('sidebarClose');

    if (toggle && sidebar) {
        toggle.addEventListener('click', () => sidebar.classList.add('open'));
    }
    if (close && sidebar) {
        close.addEventListener('click', () => sidebar.classList.remove('open'));
    }

    document.addEventListener('click', (e) => {
        if (sidebar && sidebar.classList.contains('open') &&
            !sidebar.contains(e.target) &&
            toggle && !toggle.contains(e.target)) {
            sidebar.classList.remove('open');
        }
    });
}

/* ─── Range Sliders ─── */
function initSliders() {
    const budgetSlider = document.getElementById('budgetSlider');
    const budgetMax = document.getElementById('budgetMax');

    if (budgetSlider && budgetMax) {
        budgetSlider.addEventListener('input', (e) => { budgetMax.value = e.target.value; });
        budgetMax.addEventListener('input', (e) => { budgetSlider.value = e.target.value; });
    }
}

/* ─── Animated Stat Counters ─── */
function initStatCounters() {
    const counters = document.querySelectorAll('.stat-number[data-target]');

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const target = parseInt(entry.target.dataset.target);
                animateCounter(entry.target, target);
                observer.unobserve(entry.target);
            }
        });
    }, { threshold: 0.3 });

    counters.forEach(counter => observer.observe(counter));
}

function animateCounter(element, target) {
    const duration = 1500;
    const step = target / (duration / 16);
    let current = 0;

    const timer = setInterval(() => {
        current += step;
        if (current >= target) {
            current = target;
            clearInterval(timer);
        }
        element.textContent = Math.round(current).toLocaleString();
        if (target === 98) {
            element.textContent = Math.round(current) + '%';
        }
    }, 16);
}

/* ─── Form Submit with Loading Animation ─── */
function initFormSubmit() {
    const form = document.getElementById('recommendForm');
    const overlay = document.getElementById('loadingOverlay');

    if (form && overlay) {
        form.addEventListener('submit', (e) => {
            overlay.classList.add('active');
            const sidebar = document.getElementById('sidebar');
            if (sidebar) sidebar.classList.remove('open');
        });
    }
}

/* ─── Toggle Details ─── */
function toggleDetails(btn) {
    const content = btn.nextElementSibling;
    const isOpen = content.classList.contains('show');

    btn.classList.toggle('active');
    content.classList.toggle('show');

    if (!isOpen) {
        const fills = content.querySelectorAll('.perf-fill');
        fills.forEach(fill => {
            const width = fill.dataset.width;
            setTimeout(() => {
                fill.style.width = Math.min(width, 100) + '%';
            }, 100);
        });
    }
}

/* ─── Animate Score Bars on Page Load ─── */
function initScoreAnimations() {
    const scoreFills = document.querySelectorAll('.score-fill');
    setTimeout(() => {
        scoreFills.forEach(fill => {
            const width = fill.style.width;
            fill.style.width = '0%';
            setTimeout(() => { fill.style.width = width; }, 100);
        });
    }, 300);
}

/* ─── Animate Performance Bars on Scroll ─── */
function animateProgressBars() {
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const fills = entry.target.querySelectorAll('.perf-fill');
                fills.forEach(fill => {
                    const width = fill.dataset.width;
                    setTimeout(() => { fill.style.width = Math.min(width, 100) + '%'; }, 200);
                });
            }
        });
    }, { threshold: 0.3 });

    document.querySelectorAll('.perf-bars').forEach(bar => observer.observe(bar));
}

/* ─── Favorites System (localStorage) ─── */
function initFavorites() {
    updateFavCount();
    updateFavButtons();

    const favBtn = document.getElementById('favoritesBtn');
    const favModal = document.getElementById('favoritesModal');
    const closeBtn = document.getElementById('closeFavModal');

    if (favBtn && favModal) {
        favBtn.addEventListener('click', () => {
            renderFavoritesList();
            favModal.classList.add('active');
        });
    }
    if (closeBtn && favModal) {
        closeBtn.addEventListener('click', () => favModal.classList.remove('active'));
    }
    if (favModal) {
        favModal.addEventListener('click', (e) => {
            if (e.target === favModal) favModal.classList.remove('active');
        });
    }
}

function getFavorites() {
    try { return JSON.parse(localStorage.getItem('carFavorites') || '[]'); }
    catch { return []; }
}

function saveFavorites(favs) {
    localStorage.setItem('carFavorites', JSON.stringify(favs));
    updateFavCount();
}

function toggleFavorite(btn, carName) {
    let favs = getFavorites();
    const idx = favs.indexOf(carName);

    if (idx === -1) {
        favs.push(carName);
        btn.classList.add('active');
        btn.querySelector('i').className = 'fas fa-heart';
        btn.querySelector('span').textContent = 'Saved';
    } else {
        favs.splice(idx, 1);
        btn.classList.remove('active');
        btn.querySelector('i').className = 'far fa-heart';
        btn.querySelector('span').textContent = 'Save';
    }

    saveFavorites(favs);
}

function updateFavCount() {
    const count = getFavorites().length;
    document.querySelectorAll('#favCount').forEach(el => el.textContent = count);
}

function updateFavButtons() {
    const favs = getFavorites();
    document.querySelectorAll('.fav-btn').forEach(btn => {
        const card = btn.closest('.car-card');
        if (card) {
            const carName = card.dataset.carName;
            if (favs.includes(carName)) {
                btn.classList.add('active');
                btn.querySelector('i').className = 'fas fa-heart';
                btn.querySelector('span').textContent = 'Saved';
            }
        }
    });
}

function renderFavoritesList() {
    const container = document.getElementById('favoritesListContainer');
    const favs = getFavorites();

    if (!container) return;

    if (favs.length === 0) {
        container.innerHTML = '<p class="empty-fav">No favorites saved yet. Find cars and save them!</p>';
        return;
    }

    container.innerHTML = favs.map(name => `
        <div class="fav-list-item">
            <span><i class="fas fa-car" style="color:var(--accent-blue);margin-right:8px;"></i>${name}</span>
            <button class="fav-remove-btn" onclick="removeFavorite('${name.replace(/'/g, "\\'")}')">
                <i class="fas fa-trash"></i> Remove
            </button>
        </div>
    `).join('');
}

function removeFavorite(carName) {
    let favs = getFavorites();
    favs = favs.filter(f => f !== carName);
    saveFavorites(favs);
    renderFavoritesList();
    updateFavButtons();
}

/* ─── Compare System ─── */
window.compareList = [];

function initCompare() {
    const section = document.getElementById('compareSection');
    if (section) {
        const cards = document.querySelectorAll('.car-card');
        if (cards.length >= 2) section.style.display = 'block';
    }
}

function addToCompare(carName) {
    if (window.compareList.includes(carName)) {
        window.compareList = window.compareList.filter(c => c !== carName);
    } else if (window.compareList.length < 2) {
        window.compareList.push(carName);
    } else {
        window.compareList.shift();
        window.compareList.push(carName);
    }
    updateCompareUI();
}

function updateCompareUI() {
    const slot1 = document.getElementById('compareSlot1');
    const slot2 = document.getElementById('compareSlot2');
    const goBtn = document.getElementById('compareGoBtn');

    if (slot1) {
        if (window.compareList[0]) {
            slot1.innerHTML = `<strong>${window.compareList[0]}</strong>`;
            slot1.classList.add('filled');
        } else {
            slot1.innerHTML = '<span>Select Car 1</span>';
            slot1.classList.remove('filled');
        }
    }

    if (slot2) {
        if (window.compareList[1]) {
            slot2.innerHTML = `<strong>${window.compareList[1]}</strong>`;
            slot2.classList.add('filled');
        } else {
            slot2.innerHTML = '<span>Select Car 2</span>';
            slot2.classList.remove('filled');
        }
    }

    if (goBtn) goBtn.disabled = window.compareList.length < 2;

    document.querySelectorAll('.compare-btn').forEach(btn => {
        const card = btn.closest('.car-card');
        if (card && window.compareList.includes(card.dataset.carName)) {
            btn.style.color = 'var(--accent-purple)';
            btn.style.background = 'rgba(168, 85, 247, 0.1)';
        } else {
            btn.style.color = '';
            btn.style.background = '';
        }
    });
}

async function runCompare() {
    if (window.compareList.length < 2) return;

    try {
        const response = await fetch('/compare', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ car1: window.compareList[0], car2: window.compareList[1] })
        });

        const data = await response.json();
        if (data.error) { alert('Error: ' + data.error); return; }
        displayCompareResults(data.car1, data.car2);
    } catch (err) {
        alert('Failed to compare cars. Please try again.');
        console.error(err);
    }
}

function displayCompareResults(car1, car2) {
    const modal = document.getElementById('compareModal');
    const body = document.getElementById('compareResultBody');

    if (!modal || !body) return;

    const specs = [
        { label: 'Brand', key: 'brand', type: 'text' },
        { label: 'Price (₹ Lakh)', key: 'price_lakh', type: 'lower' },
        { label: 'Fuel', key: 'fuel', type: 'text' },
        { label: 'Transmission', key: 'transmission', type: 'text' },
        { label: 'Segment', key: 'segment', type: 'text' },
        { label: 'Seating', key: 'seating_capacity', type: 'higher' },
        { label: 'Engine (cc)', key: 'engine_cc', type: 'higher' },
        { label: 'Mileage (km/l)', key: 'mileage', type: 'higher' },
        { label: 'Power (BHP)', key: 'power_bhp', type: 'higher' },
        { label: 'Torque (Nm)', key: 'torque_nm', type: 'higher' },
        { label: 'Safety Rating', key: 'safety_rating', type: 'higher' },
        { label: 'Airbags', key: 'airbags', type: 'higher' },
        { label: 'Boot Space (L)', key: 'boot_space_l', type: 'higher' },
        { label: 'Ground Clearance (mm)', key: 'ground_clearance_mm', type: 'higher' },
        { label: 'Premium Features', key: 'feature_flag', type: 'text' },
        { label: 'Maintenance (₹/year)', key: 'maintenance_cost_year', type: 'lower' }
    ];

    let rows = specs.map(spec => {
        let v1 = car1[spec.key], v2 = car2[spec.key];
        let c1Class = '', c2Class = '';
        if (spec.type === 'higher' && v1 !== v2) {
            if (v1 > v2) c1Class = 'compare-winner'; else c2Class = 'compare-winner';
        } else if (spec.type === 'lower' && v1 !== v2) {
            if (v1 < v2) c1Class = 'compare-winner'; else c2Class = 'compare-winner';
        }
        return `<tr><th>${spec.label}</th><td class="${c1Class}">${v1}</td><td class="${c2Class}">${v2}</td></tr>`;
    }).join('');

    body.innerHTML = `<table class="compare-table"><thead><tr><th>Specification</th><th>${car1.car_name}</th><th>${car2.car_name}</th></tr></thead><tbody>${rows}</tbody></table>`;
    modal.classList.add('active');
}

function closeCompareModal() {
    const modal = document.getElementById('compareModal');
    if (modal) modal.classList.remove('active');
}

/* ─── Voice Search (Web Speech API) ─── */
function initVoiceSearch() {
    const voiceBtn = document.getElementById('voiceBtn');
    const nlpInput = document.getElementById('nlpQuery');

    if (!voiceBtn || !nlpInput) return;

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        voiceBtn.style.display = 'none';
        return;
    }

    const recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.lang = 'en-IN';

    let isListening = false;

    voiceBtn.addEventListener('click', () => {
        if (isListening) {
            recognition.stop();
            return;
        }
        isListening = true;
        voiceBtn.classList.add('listening');
        voiceBtn.querySelector('i').className = 'fas fa-stop';
        recognition.start();
    });

    recognition.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        nlpInput.value = transcript;
        nlpInput.focus();
    };

    recognition.onend = () => {
        isListening = false;
        voiceBtn.classList.remove('listening');
        voiceBtn.querySelector('i').className = 'fas fa-microphone';
    };

    recognition.onerror = () => {
        isListening = false;
        voiceBtn.classList.remove('listening');
        voiceBtn.querySelector('i').className = 'fas fa-microphone';
    };
}

/* ─── Dark/Light Mode Toggle ─── */
function initDarkMode() {
    const toggle = document.getElementById('themeToggle');
    const icon = document.getElementById('themeIcon');

    if (!toggle || !icon) return;

    const saved = localStorage.getItem('theme');
    if (saved === 'light') {
        document.body.classList.add('light-mode');
        icon.className = 'fas fa-sun';
    }

    toggle.addEventListener('click', () => {
        document.body.classList.toggle('light-mode');
        const isLight = document.body.classList.contains('light-mode');
        icon.className = isLight ? 'fas fa-sun' : 'fas fa-moon';
        localStorage.setItem('theme', isLight ? 'light' : 'dark');
    });
}

/* ─── NLP Quick Tag Clicks ─── */
function initNLPTags() {
    document.querySelectorAll('.nlp-tag').forEach(tag => {
        tag.addEventListener('click', () => {
            const query = tag.dataset.q;
            const input = document.getElementById('nlpQuery');
            if (input) {
                input.value = query;
                input.closest('form').submit();
            }
        });
    });
}

/* ─── 3D Tilt Card Effect ─── */
function init3DTilt() {
    document.querySelectorAll('.car-card').forEach(card => {
        card.addEventListener('mousemove', (e) => {
            const rect = card.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            const centerX = rect.width / 2;
            const centerY = rect.height / 2;
            const rotateX = (y - centerY) / centerY * -3;
            const rotateY = (x - centerX) / centerX * 3;
            card.style.transform = `perspective(1000px) rotateX(${rotateX}deg) rotateY(${rotateY}deg) scale(1.01)`;
        });

        card.addEventListener('mouseleave', () => {
            card.style.transform = 'perspective(1000px) rotateX(0) rotateY(0) scale(1)';
        });
    });
}
