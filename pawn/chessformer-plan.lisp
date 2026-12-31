;;;; GPU-free dry run through the actual resident graph allocator.
;;;; Usage: sbcl --script pawn/chessformer-plan.lisp PACK [batch size ...]
(require :asdf)
(asdf:load-asd (truename (or (uiop:getenv "LISPLIGHTER_ASD")
                            (merge-pathnames "../../lisplighter/lisplighter.asd"
                                             (uiop:pathname-directory-pathname *load-truename*)))))
(asdf:load-asd (truename (merge-pathnames "../scruffy-pawn.asd"
                                        (uiop:pathname-directory-pathname *load-truename*))))
(asdf:load-system "scruffy-pawn/chessformer-resident")
(in-package #:lisplighter.resident-vulkan)
;; The test process never opens a device. Retain allocator/reset checks,
;; dispatch argument constraints and QPU matrix shape/range constraints.
(defun fake-open (library shaders &key (mib 128) shared-qpu)
  (declare (ignore library shaders mib))
  (make-arena :capacity (* 512 262144) :shared-qpu shared-qpu))
(defun fake-write (a offset v)
  (assert (<= 0 offset (+ offset (length v)) (arena-cursor a))))
(defun fake-read (a offset n)
  (assert (<= 0 offset (+ offset n) (arena-cursor a)))
  (make-array n :element-type 'single-float :initial-element 0f0))
(defun fake-op (a op params x &optional (y 1) (z 1))
  (declare (ignore a))
  (assert (member op '(:gemm :element :norm :strided :mean :embedding :normrow :attention :gemm-direct :layout :gemm-regtile :gather-rows)))
  (assert (<= (length params) 16))
  (assert (every (lambda (v) (typep v '(unsigned-byte 32))) params))
  (assert (every (lambda (v) (typep v '(integer 1 65535))) (list x y z))))
(defun check-matrix (a offset n) (assert (<= 0 offset (+ offset n) (arena-cursor a))))
(defun fake-qpu (a x y out m k n)
  (assert (and (<= 32 m 8192) (<= 1 k 4096) (<= 16 n 4096)
               (or (and (zerop (mod m 32)) (zerop (mod n 64)))
                   (and (zerop (mod m 64)) (zerop (mod n 32)))
                   (and (zerop (mod m 128)) (zerop (mod n 16))))))
  (check-matrix a x (* m k)) (check-matrix a y (* k n)) (check-matrix a out (* m n)))
(defun fake-qpu-batch (a x y out m k n count)
  (assert (and (<= 8 count 512) (zerop (mod count 8))
               (<= 1 k 4096) (<= 16 m 4096) (zerop (mod m 16))
               (<= 16 n 4096) (zerop (mod n 16))))
  (check-matrix a x (* m k count)) (check-matrix a y (* k n count))
  (check-matrix a out (* m n count)))
(setf (fdefinition 'open-arena) #'fake-open
      (fdefinition 'close-arena) (lambda (&rest x) (declare (ignore x)))
      (fdefinition 'arena-write) #'fake-write
      (fdefinition 'arena-read) #'fake-read
      (fdefinition 'arena-begin) (lambda (&rest x) (declare (ignore x)))
      (fdefinition 'arena-end) (lambda (&rest x) (declare (ignore x)))
      (fdefinition 'arena-dispatch) #'fake-op
      (fdefinition 'arena-qpu-gemm) #'fake-qpu
      (fdefinition 'arena-qpu-gemm-batch) #'fake-qpu-batch
      (fdefinition 'arena-qpu-overwrites-p) (constantly t)
      (fdefinition 'arena-qpu-batch-supported-p) (constantly t))
(in-package #:cl-user)
(let* ((args (uiop:command-line-arguments))
       (model (scruffy.pawn:load-chessformer (first args)))
       (rv (scruffy.pawn-resident:open-chessformer-resident model nil nil
              :shared-qpu t :norm-row t :fast-layout t :batch-qpu t :fused-layout t :narrow-padding t)))
  (format t "Allocated persistent weights ~,3F MiB~%" (/ (scruffy.pawn-resident:resident-weight-bytes rv) 1048576d0))
  (dolist (n (mapcar #'parse-integer (rest args)))
    (let ((boards (make-array (* 64 n) :element-type '(unsigned-byte 8) :initial-element 0))
          (aux (make-array (* 2 n) :element-type '(unsigned-byte 8) :initial-element 0)))
      (scruffy.pawn-resident:chessformer-resident-forward rv boards aux)
      (let ((mib (/ (scruffy.pawn-resident:resident-peak-bytes rv) 1048576d0)))
        (format t "Batch ~D requires ~,3F MiB; ~A 75 MiB~%" n mib (if (<= mib 75) "fits" "exceeds"))))))
