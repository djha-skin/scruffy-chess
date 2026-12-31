;;;; Single-root, policy-prioritized batched PUCT.
;;;; Inference has at most SLOTS distinct pending leaves; no duplicate board
;;;; activation for a pending tree node, no mutation of the caller's game.
(in-package #:scruffy.pawn)
(defstruct node move (prior 1f0) (visits 0) (value-sum 0d0) (pending 0)
  expanded terminal children)
(defstruct reservation node game moves path terminal)
(defstruct search-result move root slots evaluated terminal-visits batches (cache-hits 0))
(defstruct (evaluation-cache (:constructor %make-cache))
  capacity entries keys (next 0) model)
(defun make-evaluation-cache (&key (capacity 4096))
  "Bounded FIFO cache of exact side-oriented neural inputs; never cache a search result."
  (check-type capacity (integer 1 32768))
  (%make-cache :capacity capacity :entries (make-hash-table :test #'equalp)
               :keys (make-array capacity :initial-element nil)))
(defun clear-evaluation-cache (cache)
  (clrhash (evaluation-cache-entries cache))
  (fill (evaluation-cache-keys cache) nil)
  (setf (evaluation-cache-next cache) 0 (evaluation-cache-model cache) nil))
(defun cache-insert (cache key output)
  (let* ((next (evaluation-cache-next cache)) (keys (evaluation-cache-keys cache)) (old (aref keys next)))
    (when old (remhash old (evaluation-cache-entries cache)))
    (setf (aref keys next) key
          (gethash key (evaluation-cache-entries cache)) output
          (evaluation-cache-next cache) (mod (1+ next) (evaluation-cache-capacity cache)))))
(defun classical-clock-budget (own opponent increment &key (cap 30d0) (reserve .5d0))
  "Seconds per move. Seirawan v0.23 two-clock geometric allocation; fixed visit cap still applies."
  (let* ((shared (min own (or opponent own))) (surplus (max 0d0 (- own shared)))
         (f20 (- 1d0 (expt 2d0 (/ -1d0 20d0))))
         (f15 (- 1d0 (expt 2d0 (/ -1d0 15d0)))))
    (max 0d0 (min cap (- own reserve) (+ increment (* .9d0 (+ (* shared f20) (* surplus f15))))))))
(defun clone-game (game)
  (queen:make-game :board (copy-seq (queen:game-board game))
                   :side (queen:game-side game) :state (queen:game-state game)
                   :enpa (queen:game-enpa game) :halfmove (queen:game-halfmove game)
                   :fullmove (queen:game-fullmove game)))
(defun encode-game (game &key (legal-en-passant t))
  "Pawn's side-to-move orientation, a1=0, own 1–6, opposing 7–12.
By default use only legal en passant as python-chess's Board.fen() does.
The raw-FEN numerical fixtures use LEGAL-EN-PASSANT NIL."
  (let* ((flip (/= (queen:game-side game) queen:+white+))
         (board (queen:game-board game))
         (tokens (make-array 64 :element-type '(unsigned-byte 8) :initial-element 0))
         (aux (make-array 2 :element-type '(unsigned-byte 8) :initial-element 0))
         (ep (queen:game-enpa game)))
    (dotimes (rank 8)
      (dotimes (file 8)
        (let ((piece (queen:board-get board (queen:board-index rank file))))
          (unless (zerop piece)
            (let ((own (not (eql (queen:is-white? piece) flip)))
                  (sq (+ (* rank 8) file)))
              (setf (aref tokens (if flip (logxor sq 56) sq))
                    (+ (scruffy-chess::native-piece-type piece) (if own 1 7))))))))
    (loop for mask in (if flip '(4 8 1 2) '(1 2 4 8))
          for bit from 0 when (logtest mask (queen:game-state game))
            do (setf (aref aux 0) (logior (aref aux 0) (ash 1 bit))))
    (when (and ep (or (not legal-en-passant)
                     (some #'queen:move-enpa? (queen:game-compute-moves game))))
      (setf (aref aux 1) (1+ (queen:index-col ep))))
    (values tokens aux)))
(defun move-index (move game)
  (flet ((sq (index)
           (let ((s (+ (* 8 (queen:index-row index)) (queen:index-col index))))
             (if (= (queen:game-side game) queen:+white+) s (logxor s 56)))))
    (+ (* 64 (sq (queen:move-from move))) (sq (queen:move-to move)))))
(defgeneric model-policy-index (model move game)
  (:documentation "Model-specific policy index for an exact legal move."))
(defmethod model-policy-index ((model t) move game) (move-index move game))
(defun current-key (game &optional moves)
  (let ((scruffy-chess::*game* game))
    (scruffy-chess::position-key (or moves (queen:game-compute-moves game)))))
(defun copy-history (history game)
  (let ((h (make-hash-table :test #'equalp)))
    (when history (maphash (lambda (k v) (setf (gethash k h) v)) history))
    (let ((key (current-key game)))
      (when (zerop (gethash key h 0)) (setf (gethash key h) 1)))
    h))
(defun terminal-value (game moves history)
  ;; Reuse the existing exact checkmate/stalemate/material/50-move/threefold
  ;; adjudication. Convert absolute White result to side-to-move perspective.
  (let* ((scruffy-chess::*game* game) (scruffy-chess::*history* history)
         (state (scruffy-chess::native-state moves)))
    (when (second state) (float (* (first state) (second state)) 1d0))))
(defun eval-value (x) (float (- (* 2f0 (sigmoid-real x)) 1f0) 1d0))
(defun expand-node (node game moves policy base temp &optional model)
  ;; The model shares a policy index for four promotions. Preserve all legal
  ;; options with equal shares of that index's probability mass.
  (let ((counts (make-hash-table)) (pairs nil) (maxlog most-negative-double-float))
    (dolist (m moves)
      (let* ((idx (model-policy-index model m game)) (logit (/ (float (aref policy (+ base idx)) 1d0) temp)))
        (incf (gethash idx counts 0))
        (setf maxlog (max maxlog logit))
        (push (list m idx logit) pairs)))
    (let* ((weights (mapcar (lambda (p) (/ (exp (- (third p) maxlog)) (gethash (second p) counts))) pairs))
           (total (reduce #'+ weights)))
      (setf (node-expanded node) t
            (node-children node)
            (loop for p in pairs for w in weights
                  collect (make-node :move (first p) :prior (float (/ w total) 1f0)))))))
(defun node-mean (node)
  (if (plusp (node-visits node)) (/ (node-value-sum node) (node-visits node)) 0d0))
(defun puct-score (child parent c fpu)
  ;; Node's value is from its own side-to-move, hence negate for the parent.
  ;; Virtual loss reserves pending leaves and penalizes pending subtrees.
  (let* ((n (+ (node-visits child) (node-pending child)))
         (q (if (plusp n) (/ (- (- (node-value-sum child)) (node-pending child)) n) fpu))
         (u (/ (* c (node-prior child)
                  (sqrt (float (max 1 (+ (node-visits parent) (node-pending parent))) 1d0)))
               (1+ n))))
    (+ q u)))
(defun reserve-leaf (node game history path c fpu-reduction)
  "Select the best available leaf, skipping all reserved leaves.
PATH is leaf-to-root for alternating-sign backup."
  (cond
    ((node-terminal node) (make-reservation :node node :game game :path path :terminal (node-terminal node)))
    ((not (node-expanded node))
     (unless (plusp (node-pending node))
       (let* ((moves (queen:game-compute-moves game)) (terminal (terminal-value game moves history)))
         (make-reservation :node node :game game :moves moves :path path :terminal terminal))))
    (t
     (let* ((visited-prior (loop for child in (node-children node) when (plusp (node-visits child)) sum (node-prior child)))
            (fpu (- (node-mean node) (* fpu-reduction (sqrt (float visited-prior 1d0)))))
            (ordered (stable-sort (copy-list (node-children node)) #'> :key (lambda (child) (puct-score child node c fpu)))))
       (loop for child in ordered
             unless (and (not (node-expanded child)) (plusp (node-pending child)))
               do (let ((next (clone-game game)))
                    (queen:game-move next (node-move child))
                    (let ((key (current-key next)))
                      (incf (gethash key history 0))
                      (let ((result (unwind-protect
                                        (reserve-leaf child next history (cons child path) c fpu-reduction)
                                      (when (zerop (decf (gethash key history))) (remhash key history)))))
                        (when result (return result))))))))))
(defun backup (path value)
  (dolist (n path)
    (incf (node-visits n))
    (incf (node-value-sum n) value)
    (setf value (- value))))
(defun mark-pending (path delta)
  (dolist (n path)
    (incf (node-pending n) delta)
    (assert (>= (node-pending n) 0))))
(defun evaluate-reservations (model requests evaluator temp)
  (let* ((n (length requests))
         (boards (make-array (* n 64) :element-type '(unsigned-byte 8)))
         (aux (make-array (* n 2) :element-type '(unsigned-byte 8))))
    (loop for r in requests for i from 0 do
      (multiple-value-bind (tokens flags) (encode-game (reservation-game r))
        (replace boards tokens :start1 (* i 64))
        (replace aux flags :start1 (* i 2))))
    (multiple-value-bind (pol val) (funcall evaluator model boards aux)
      (unless (and (= (length pol) (* n (model-policy-size model))) (= (length val) n))
        (error "Invalid batched evaluator output"))
      (loop for r in requests for i from 0 do
        (mark-pending (reservation-path r) -1)
        (expand-node (reservation-node r) (reservation-game r) (reservation-moves r)
                     pol (* i (model-policy-size model)) temp model)
        (backup (reservation-path r) (eval-value (aref val i)))))))
(defun evaluate-with-cache (model requests evaluator temp cache)
  ;; Exact 66-byte model input identity, not a hash-only identity. Repetition
  ;; and checkmate are adjudicated separately for each path before inference.
  ;; Preserve reservation order on backup and coalesce duplicate GPU inputs.
  (unless (eq model (evaluation-cache-model cache))
    (clear-evaluation-cache cache) (setf (evaluation-cache-model cache) model))
  (let* ((entries (make-hash-table :test #'equalp)) (missing nil)
         (keys (loop for r in requests collect
                 (multiple-value-bind (tokens flags) (encode-game (reservation-game r))
                   (let ((key (concatenate '(vector (unsigned-byte 8)) tokens flags)))
                     (unless (gethash key entries)
                       (let ((hit (gethash key (evaluation-cache-entries cache))))
                         (setf (gethash key entries) (or hit :pending))
                         (unless hit (push key missing))))
                     key))))
         (n (length missing)))
    (when (plusp n)
      (setf missing (nreverse missing))
      (let ((boards (make-array (* n 64) :element-type '(unsigned-byte 8)))
            (aux (make-array (* n 2) :element-type '(unsigned-byte 8))))
        (loop for key in missing for i from 0 do
          (replace boards key :start1 (* i 64) :end2 64)
          (replace aux key :start1 (* i 2) :start2 64))
        (multiple-value-bind (pol val) (funcall evaluator model boards aux)
          (unless (and (= (length pol) (* n (model-policy-size model))) (= (length val) n))
            (error "Invalid batched evaluator output"))
          (loop for key in missing for i from 0
                for out = (cons (subseq pol (* i (model-policy-size model)) (* (1+ i) (model-policy-size model))) (aref val i)) do
            (setf (gethash key entries) out) (cache-insert cache key out)))))
    (loop for r in requests for key in keys for out = (gethash key entries) do
      (mark-pending (reservation-path r) -1)
      (expand-node (reservation-node r) (reservation-game r) (reservation-moves r) (car out) 0 temp model)
      (backup (reservation-path r) (eval-value (cdr out))))
    (values n (- (length requests) n))))
(defun search-pawn (model game &key (slots 128) (budget 512) history
                                    (c .8d0) (policy-temperature 1.3d0) (fpu-reduction .6d0)
                                    (evaluator #'pawn-forward) cache time-limit stop-p
                                    (seconds-per-board .034d0) (batch-overhead .30d0) reuse-root)
  "BUDGET counts visits, including terminal and cache hits. TIME-LIMIT
is a conservative soft wall-clock budget in seconds; shrink the next batch
to fit, do not launch a GPU call when its estimated duration exceeds time.
GPU submission cannot be interrupted, so keep an additional clock reserve.
REUSE-ROOT is an already searched root for exactly the same game and history;
BUDGET is the total visit target, including existing visits. No pending
reservations may remain. With no TIME-LIMIT and no CACHE the original
fixed-visit behavior is preserved."
  (check-type slots (integer 1 128))
  (check-type budget (integer 1 *))
  (assert (and (> c 0) (> policy-temperature 0) (>= fpu-reduction 0)))
  (assert (and (> seconds-per-board 0) (>= batch-overhead 0) (or (null time-limit) (>= time-limit 0))))
  (let* ((root (or reuse-root (make-node))) (history (copy-history history game))
         (evaluated 0) (terminal-visits 0) (cache-hits 0) (batches nil)
         (deadline (and time-limit (+ (get-internal-real-time) (* time-limit internal-time-units-per-second)))))
    (assert (zerop (node-pending root)))
    (labels ((remaining () (if deadline (/ (- deadline (get-internal-real-time)) internal-time-units-per-second 1d0) most-positive-double-float))
             (capacity ()
               (cond ((and stop-p (funcall stop-p)) 0)
                     (deadline (max 0 (min slots (floor (/ (- (remaining) batch-overhead) seconds-per-board)))))
                     (t slots))))
      (loop while (< (node-visits root) budget) do
        (let ((requests nil) (limit (capacity)))
          (when (zerop limit) (return))
          (loop while (and (< (length requests) limit)
                           (< (+ (node-visits root) (length requests)) budget)
                           (or (not stop-p) (not (funcall stop-p)))
                           (or (not deadline) (< (length requests) (capacity)))) do
            (let ((r (reserve-leaf root game history (list root) c fpu-reduction)))
              (unless r (return))
              (if (reservation-terminal r)
                  (progn
                    (setf (node-terminal (reservation-node r)) (reservation-terminal r))
                    (backup (reservation-path r) (reservation-terminal r))
                    (incf terminal-visits))
                  (progn (mark-pending (reservation-path r) 1)
                         (push r requests)))
              (when (node-terminal root) (return))))
          ;; Reservation work itself takes time; trim unsubmitted leaves if the
          ;; clock now supports fewer slots. Undo every trimmed reservation.
          (when (or deadline stop-p)
            (loop while (> (length requests) (capacity)) do
              (mark-pending (reservation-path (pop requests)) -1)))
          (cond (requests
                 (let* ((ordered (nreverse requests)) (start (get-internal-real-time)))
                   (multiple-value-bind (n hits)
                       (if cache
                           (evaluate-with-cache model ordered evaluator policy-temperature cache)
                           (progn (evaluate-reservations model ordered evaluator policy-temperature)
                                  (values (length ordered) 0)))
                     (when (plusp n)
                       (push n batches)
                       (let ((elapsed (/ (- (get-internal-real-time) start) internal-time-units-per-second 1d0)))
                         ;; Only increase the conservative rate on unexpected latency.
                         (setf seconds-per-board (max seconds-per-board (/ (max 0d0 (- elapsed batch-overhead)) n)))))
                     (incf evaluated n) (incf cache-hits hits))))
                ((node-terminal root) (return))
                ((>= (node-visits root) budget) (return))
                ((and (or deadline stop-p) (zerop (capacity))) (return))
                (t (error "No free search leaves and no pending batch")))))
      (let ((best (first (stable-sort (copy-list (node-children root))
                                      (lambda (a b)
                                        (or (> (node-visits a) (node-visits b))
                                            (and (= (node-visits a) (node-visits b))
                                                 (or (< (node-mean a) (node-mean b))
                                                     (and (= (node-mean a) (node-mean b))
                                                          (> (node-prior a) (node-prior b)))))))))))
        (make-search-result :move (or (and best (node-move best))
                                     ;; No time for even one inference: return a legal move,
                                     ;; except for an already adjudicated terminal root.
                                     (and (or deadline stop-p) (not (node-expanded root)) (not (node-terminal root))
                                          (let ((moves (queen:game-compute-moves game)))
                                            (unless (terminal-value game moves history) (first moves)))))
                            :root root :slots slots :evaluated evaluated :terminal-visits terminal-visits
                            :cache-hits cache-hits :batches (nreverse batches))))))
