# Research Questions

This document defines the four core research questions of the project.

---

## RQ1 — Application-Layer Detection

**Can machine-learning classifiers trained on application-layer textual features detect LLM-targeted attacks embedded in WebSocket messages?**

This question investigates whether features derived from the semantic content of messages (text length, word count, entropy, attack-specific keyword signals, code-like patterns, URL presence, etc.) are sufficient for accurate detection. It establishes the upper bound for detection performance when full payload access is available.

---

## RQ2 — Transport-Layer Detection (Encrypted Traffic)

**Can machine-learning classifiers trained exclusively on TCP/IP and WebSocket metadata detect attacks in encrypted WebSocket traffic without accessing message payloads?**

This question addresses the realistic deployment scenario where message content is encrypted and the detection system can only observe metadata: payload size, timing between messages, message index, cumulative byte counts, and traffic direction. The goal is to determine whether structural traffic patterns alone carry enough signal to distinguish malicious from benign sessions.

---

## RQ3 — Algorithm and Feature Set Comparison

**Which algorithms and feature sets achieve the best detection performance at each detection layer, and what is the performance gap between application-layer and transport-layer detection?**

This question compares multiple ML classifiers (Logistic Regression, Random Forest, SVM, Gradient Boosting / XGBoost, Isolation Forest) within each detection layer. It quantifies the cost of losing payload access by measuring the F1, ROC-AUC, and accuracy gap between Layer 1 (application) and Layer 2 (transport).

---

## RQ4 — Dual-Layer Architecture

**Does a dual-layer detection architecture that combines application-layer text features with transport-layer metadata outperform the single-layer baselines implemented in this study, and how does it compare with single-layer approaches discussed in the existing literature?**

This question evaluates whether combining both feature sets produces synergistic gains over either single-layer approach alone. It also positions the dual-layer results in the context of related work on network intrusion detection, prompt injection detection, and encrypted traffic analysis.
