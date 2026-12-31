(defpackage #:scruffy.leela-reference (:use #:cl) (:export #:inspect-model))
(in-package #:scruffy.leela-reference)

(defun inspect-model (path &key inventory)
  "Inspect an ONNX reference via standalone LispLighter; no model is executed yet."
  (let ((graph (lisplighter.onnx:read-graph path)))
    (lisplighter.onnx:graph-summary graph)
    (when inventory
      (dolist (tns (lisplighter.onnx:graph-initializers graph))
        (format t "~A~C~S~C~D~C~D~%" (lisplighter.onnx:tensor-info-name tns) #\Tab
                (lisplighter.onnx:tensor-info-dimensions tns) #\Tab
                (lisplighter.onnx:tensor-info-data-type tns) #\Tab
                (lisplighter.onnx:tensor-info-element-count tns))))
    (values)))
