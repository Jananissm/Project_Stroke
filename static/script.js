// Webcam stream
navigator.mediaDevices.getUserMedia({ video: true })
.then(stream => {
    document.getElementById('video').srcObject = stream;
})
.catch(err => console.error("Webcam error:", err));

// Image upload
document.getElementById('uploadForm').onsubmit = function(e) {
    e.preventDefault();
    let formData = new FormData(this);
    fetch('/predict_image', { method: 'POST', body: formData })
    .then(res => res.json())
    .then(data => {
        document.getElementById('result').innerText = 
            `${data.prediction} (${data.confidence}%)`;
    })
    .catch(err => console.error(err));
};
