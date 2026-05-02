const imageInput = document.getElementById('imageInput');
const preview = document.getElementById('preview');

imageInput.addEventListener('change', function() {
    const file = imageInput.files[0];

    if(file) {
        preview.src = URL.createObjectURL(file);
        preview.style.display = 'block';
    }
});

async function predictImage() {
    const file = imageInput.files[0];

    if(!file) {
        alert('Please upload image');
        return;
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('http://127.0.0.1:5000/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        document.getElementById('result').innerText =
            'Prediction: ' + data.prediction;

        document.getElementById('confidence').innerText =
            'Confidence: ' + data.confidence + '%';

        document.getElementById('cnn').innerText =
            'CNN Score: ' + data.cnn_score;

        document.getElementById('rnn').innerText =
            'RNN Score: ' + data.rnn_score;

    } catch(error) {
        console.error(error);
        alert('Prediction failed');
    }
}
