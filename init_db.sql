CREATE TABLE patients (
    id SERIAL PRIMARY KEY,
    username VARCHAR(100) NOT NULL,
    email VARCHAR(255) NOT NULL,
    phone VARCHAR(15) NOT NULL,
    gender VARCHAR(20) NOT NULL,
    ailment_type VARCHAR(100) NOT NULL CHECK (ailment_type IN (
        'Breathing and Support',
        'Prosody and Expression',
        'Speech Rate and Rhythm',
        'Articulation and Pronunciation',
        'Pitch and Tone Control',
        'Voice Quality Issues',
        'Not diagnosed'
    )),
    problem_description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE patient_waveforms (
    id SERIAL PRIMARY KEY,
    patient_id INT REFERENCES patients(id) ON DELETE CASCADE,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    waveform_file VARCHAR(255)
);

CREATE TABLE patient_otps (
    id SERIAL PRIMARY KEY,
    patient_id INT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    otp_code VARCHAR(10) NOT NULL,
    otp_expiry TIMESTAMP NOT NULL,
    is_verified BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

INSERT INTO patients (username, email, phone, gender, ailment_type, problem_description)
VALUES
('Aarav Sharma', 'aarav.sharma@example.com', '9876543210', 'Male', 'Speech Rate and Rhythm', 'Patient speaks too fast, affecting clarity.'),
('Diya Patel', 'diya.patel@example.com', '9123456780', 'Female', 'Pitch and Tone Control', 'Difficulty maintaining consistent pitch while speaking.'),
('Rohan Iyer', 'rohan.iyer@example.com', '9988776655', 'Male', 'Breathing and Support', 'Shortness of breath affecting voice projection.'),
('Meera Nair', 'meera.nair@example.com', '9785612340', 'Female', 'Prosody and Expression', 'Flat tone with limited emotional variation.'),
('Aditya Singh', 'aditya.singh@example.com', '9654321870', 'Male', 'Articulation and Pronunciation', 'Trouble pronouncing certain consonants clearly.'),
('Sneha Rao', 'sneha.rao@example.com', '9345612890', 'Female', 'Voice Quality Issues', 'Voice sounds hoarse and strained.'),
('Karan Gupta', 'karan.gupta@example.com', '9001122334', 'Male', 'Not diagnosed', 'Initial consultation pending.');
INSERT INTO patient_waveforms (patient_id, waveform_file)
VALUES
(1, 'waveforms/aarav_2025_01.wav'),
(2, 'waveforms/diya_2025_02.wav'),
(3, 'waveforms/rohan_2025_03.wav'),
(4, 'waveforms/meera_2025_04.wav'),
(5, 'waveforms/aditya_2025_05.wav'),
(6, 'waveforms/sneha_2025_06.wav'),
(7, 'waveforms/karan_2025_07.wav');

INSERT INTO patient_otps (patient_id, otp_code, otp_expiry, is_verified)
VALUES
(1, '483920', NOW() + INTERVAL '10 minutes', TRUE),
(2, '736451', NOW() + INTERVAL '10 minutes', FALSE),
(3, '192837', NOW() + INTERVAL '10 minutes', TRUE),
(4, '563829', NOW() + INTERVAL '10 minutes', FALSE),
(5, '847362', NOW() + INTERVAL '10 minutes', TRUE),
(6, '019283', NOW() + INTERVAL '10 minutes', FALSE),
(7, '475920', NOW() + INTERVAL '10 minutes', FALSE);

SELECT * FROM patients;