let videoFile = null;
let isProcessing = false;
let videoId = null;
let frameCount = 0;
let startTime = null;
let detectionCount = 0;
let totalSuspiciousProb = 0;
let framesWithPrediction = 0;

const uploadZone = document.getElementById('uploadZone');
const videoInput = document.getElementById('videoInput');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const fileSize = document.getElementById('fileSize');
const removeFile = document.getElementById('removeFile');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const videoSection = document.getElementById('videoSection');
const videoStream = document.getElementById('videoStream');
const statsSection = document.getElementById('statsSection');
const statusBadge = document.getElementById('statusBadge');
const statusText = statusBadge.querySelector('.status-text');
const predictionLabel = document.getElementById('predictionLabel');
const predictionConfidence = document.getElementById('predictionConfidence');
const framesProcessed = document.getElementById('framesProcessed');
const detectionRate = document.getElementById('detectionRate');
const processingSpeed = document.getElementById('processingSpeed');

uploadZone.addEventListener('click', () => videoInput.click());
uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('dragover');
});
uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('dragover');
});
uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
        handleFileSelect(e.dataTransfer.files[0]);
    }
});

videoInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

removeFile.addEventListener('click', () => {
    isProcessing = false;
    videoFile = null;
    videoId = null;
    videoInput.value = '';
    fileInfo.style.display = 'none';
    uploadZone.style.display = 'block';
    startBtn.disabled = true;
    stopBtn.disabled = true;
    videoSection.style.display = 'none';
    statsSection.style.display = 'none';
    videoStream.src = '';
    statusBadge.className = 'status-badge';
    statusText.textContent = 'Ready';
    predictionLabel.textContent = 'Processing...';
    predictionConfidence.textContent = '0.00';
    resetStats();
});

function handleFileSelect(file) {
    videoFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = formatFileSize(file.size);
    fileInfo.style.display = 'flex';
    uploadZone.style.display = 'none';
    startBtn.disabled = false;
    resetStats();
}

function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

function resetStats() {
    frameCount = 0;
    detectionCount = 0;
    totalSuspiciousProb = 0;
    framesWithPrediction = 0;
    startTime = null;
    framesProcessed.textContent = '0';
    detectionRate.textContent = '0%';
    processingSpeed.textContent = '0 fps';
}

function updateStats() {
    framesProcessed.textContent = frameCount;
    
    if (detectionCount > 0) {
        const avgSuspiciousProb = (totalSuspiciousProb / detectionCount) * 100;
        detectionRate.textContent = avgSuspiciousProb.toFixed(1) + '%';
    } else if (framesWithPrediction > 0) {
        detectionRate.textContent = '0%';
    } else {
        detectionRate.textContent = '0%';
    }
}

async function startInference() {
    if (!videoFile || isProcessing) return;
    
    isProcessing = true;
    startBtn.disabled = true;
    stopBtn.disabled = false;
    videoSection.style.display = 'block';
    statsSection.style.display = 'block';
    
    statusBadge.className = 'status-badge processing';
    statusText.textContent = 'Processing';
    resetStats();
    startTime = Date.now();
    
    const formData = new FormData();
    formData.append('file', videoFile);
    
    try {
        const uploadResponse = await fetch('/upload_video', {
            method: 'POST',
            body: formData
        });
        
        if (!uploadResponse.ok) {
            throw new Error('Upload failed');
        }
        
        const data = await uploadResponse.json();
        videoId = data.video_id;
        
        videoStream.src = `/stream/${videoId}?t=${Date.now()}`;
        
        if (!window.statsIntervals) {
            window.statsIntervals = [];
        }
        
        let lastFrameTime = Date.now();
        let lastPredictionState = {label: '', prob: 0};
        
        let statsUpdateInterval = setInterval(async () => {
            if (!isProcessing) {
                clearInterval(statsUpdateInterval);
                return;
            }
            
            try {
                const predResponse = await fetch(`/prediction/${videoId}`);
                if (predResponse.ok) {
                    const predData = await predResponse.json();
                    const currentLabel = predData.label || '';
                    const currentProb = predData.prob || 0;
                    
                    if (currentLabel === 'COMPLETED') {
                        clearInterval(statsUpdateInterval);
                        clearInterval(checkCompletionInterval);
                        if (isProcessing) {
                            statusBadge.className = 'status-badge success';
                            statusText.textContent = 'Completed';
                            isProcessing = false;
                            startBtn.disabled = false;
                            stopBtn.disabled = true;
                        }
                        return;
                    }
                    
                    if (predictionLabel && predictionConfidence) {
                        predictionLabel.textContent = currentLabel;
                        predictionConfidence.textContent = (currentProb * 100).toFixed(1) + '%';
                        
                        if (currentLabel !== 'Processing...' && currentLabel !== '' && currentProb > 0) {
                            if (currentLabel !== lastPredictionState.label || Math.abs(currentProb - lastPredictionState.prob) > 0.01) {
                                framesWithPrediction++;
                                if (currentLabel === 'SUSPICIOUS') {
                                    totalSuspiciousProb += currentProb;
                                    detectionCount++;
                                }
                                lastPredictionState = {label: currentLabel, prob: currentProb};
                            }
                        }
                    }
                }
            } catch (e) {
            }
            
            const now = Date.now();
            if (now - lastFrameTime >= 33) {
                frameCount++;
                lastFrameTime = now;
            }
            
            if (startTime && now > startTime) {
                const elapsed = (now - startTime) / 1000;
                if (elapsed > 0 && frameCount > 0) {
                    const fps = frameCount / elapsed;
                    processingSpeed.textContent = fps.toFixed(1) + ' fps';
                }
            }
            
            updateStats();
        }, 100);
        window.statsIntervals.push(statsUpdateInterval);
        
        let checkCompletionInterval = setInterval(async () => {
            if (!isProcessing) {
                clearInterval(checkCompletionInterval);
                return;
            }
            
            try {
                const predResponse = await fetch(`/prediction/${videoId}`);
                if (predResponse.ok) {
                    const predData = await predResponse.json();
                    const currentLabel = predData.label || '';
                    
                    if (currentLabel === 'COMPLETED') {
                        clearInterval(statsUpdateInterval);
                        clearInterval(checkCompletionInterval);
                        if (isProcessing) {
                            statusBadge.className = 'status-badge success';
                            statusText.textContent = 'Completed';
                            isProcessing = false;
                            startBtn.disabled = false;
                            stopBtn.disabled = true;
                        }
                        return;
                    }
                }
            } catch (e) {
            }
            
        }, 200);
        window.statsIntervals.push(checkCompletionInterval);
        
        videoStream.onerror = () => {
            setTimeout(() => {
                clearInterval(statsUpdateInterval);
                clearInterval(checkCompletionInterval);
                if (isProcessing) {
                    statusBadge.className = 'status-badge success';
                    statusText.textContent = 'Completed';
                    isProcessing = false;
                    startBtn.disabled = false;
                    stopBtn.disabled = true;
                }
            }, 1000);
        };
        
    } catch (error) {
        statusBadge.className = 'status-badge error';
        statusText.textContent = 'Error';
        alert('Error: ' + error.message);
        isProcessing = false;
        startBtn.disabled = false;
        stopBtn.disabled = true;
    }
}

function stopInference() {
    isProcessing = false;
    videoStream.src = '';
    startBtn.disabled = false;
    stopBtn.disabled = true;
    statusBadge.className = 'status-badge';
    statusText.textContent = 'Stopped';
    
    const intervals = window.statsIntervals || [];
    intervals.forEach(interval => clearInterval(interval));
    window.statsIntervals = [];
}

startBtn.addEventListener('click', startInference);
stopBtn.addEventListener('click', stopInference);


