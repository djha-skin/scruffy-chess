(in-package #:scruffy-chess)

;; Queen supplies 0x88 legal move generation and board mutation; Scruffy
;; supplies game history, the adjudication policy and the raw model encoding.
;; No subprocess or foreign-language runtime is used.
(defvar *game* nil)
(defvar *history* nil)

(defun native-turn () (if (= (queen:game-side *game*) queen:+white+) 1 -1))

(defun native-move-text (move)
  (let ((queen:*unicode* nil))
    (concatenate 'string
                 (queen:index-field (queen:move-from move))
                 (queen:index-field (queen:move-to move))
                 (if (queen:move-promote? move)
                     (string (char-downcase (queen:piece-char (queen:move-promoted-piece move))))
                     ""))))

(defun native-legal-moves ()
  (queen:game-compute-moves *game*))

(defun native-legal-ep (moves)
  ;; Repetition identity uses the EP square only if a legal EP capture exists.
  (and (queen:game-enpa *game*)
       (some #'queen:move-enpa? moves)
       (queen:game-enpa *game*)))

(defun position-key (moves)
  (let ((key (make-array 67 :element-type '(unsigned-byte 8) :initial-element 0))
        (board (queen:game-board *game*)))
    (dotimes (rank 8)
      (dotimes (file 8)
        (setf (aref key (+ (* rank 8) file))
              (queen:board-get board (queen:board-index rank file)))))
    (setf (aref key 64) (queen:game-side *game*)
          (aref key 65) (queen:game-state *game*)
          (aref key 66) (or (native-legal-ep moves) 255))
    key))

(defun record-position (&optional (moves (native-legal-moves)))
  (incf (gethash (position-key moves) *history* 0)))

(defun native-push (move)
  (queen:game-move *game* move)
  (record-position)
  t)

(defun native-play (uci)
  (let ((move (find uci (native-legal-moves) :key #'native-move-text :test #'string=)))
    (unless move (error "Illegal move ~A" uci))
    (native-push move)))

(defun native-load-fen (fen)
  (setf *game* (queen:make-game)
        *history* (make-hash-table :test #'equalp))
  ;; Training FENs are curated legal standard chess positions. Queen parses
  ;; these; reject obviously malformed castling/EP/king state before searching.
  (queen:reset-from-fen *game* fen)
  (let ((kings (make-array 2 :initial-element 0))
        (board (queen:game-board *game*)))
    (dotimes (rank 8)
      (dotimes (file 8)
        (let ((p (queen:board-get board (queen:board-index rank file))))
          (unless (zerop p)
            (when (queen:is-king? p) (incf (aref kings (if (queen:is-white? p) 0 1))))
            (when (and (queen:is-pawn? p) (or (= rank 0) (= rank 7)))
              (error "Invalid pawn rank in FEN"))))))
    (unless (and (= 1 (aref kings 0)) (= 1 (aref kings 1)))
      (error "Invalid kings in FEN"))
    (when (queen:attacked? *game* (logxor (queen:game-side *game*) queen:+white+))
      (error "Inactive king in check in FEN"))
    (dolist (r '((1 0 7) (2 0 0) (4 7 7) (8 7 0)))
      (destructuring-bind (mask rank file) r
        (when (logtest mask (queen:game-state *game*))
          (let ((king (queen:board-get board (queen:board-index rank 4)))
                (rook (queen:board-get board (queen:board-index rank file))))
            (unless (and (queen:is-king? king) (queen:is-rook? rook)
                         (eql (queen:is-white? king) (= rank 0))
                         (eql (queen:is-white? rook) (= rank 0)))
              (error "Invalid castling rights in FEN"))))))
    (let ((ep (queen:game-enpa *game*)))
      (when ep
        (let* ((rank (queen:index-row ep)) (file (queen:index-col ep))
               (white-to-move (= (native-turn) 1))
               (pawn-rank (if white-to-move 4 3))
               (pawn (queen:board-get board (queen:board-index pawn-rank file))))
          (unless (and (= rank (if white-to-move 5 2))
                       (zerop (queen:board-get board ep))
                       (queen:is-pawn? pawn)
                       (not (eql (queen:is-white? pawn) white-to-move)))
            (error "Invalid en passant target in FEN"))))))
  (record-position)
  t)

(defun native-start (opening)
  (cond ((or (string= opening "start")
             (and (>= (length opening) 6) (string= opening "start " :end1 6)))
         (native-load-fen queen:+fen-start+)
         (when (> (length opening) 6)
           (dolist (uci (uiop:split-string (subseq opening 6) :separator " "))
             (native-play uci))))
        ((and (>= (length opening) 4) (string= opening "fen " :end1 4))
         (native-load-fen (subseq opening 4)))
        (t (error "Unknown opening")))
  t)

(defun native-piece-type (p)
  (cond ((queen:is-pawn? p) 0)
        ((queen:is-knight? p) 1)
        ((queen:is-bishop? p) 2)
        ((queen:is-rook? p) 3)
        ((queen:is-queen? p) 4)
        ((queen:is-king? p) 5)
        (t (error "Invalid piece ~D" p))))

(defun native-state (moves &optional hypothetical)
  (let* ((turn (native-turn))
         (white (= turn 1))
         (board (queen:game-board *game*))
         (features nil)
         (material 0)
         (knights 0)
         (bishop-colors 0)
         (major-or-pawn nil)
         (ep (native-legal-ep moves)))
    (dotimes (rank 8)
      (dotimes (file 8)
        (let ((p (queen:board-get board (queen:board-index rank file))))
          (unless (zerop p)
            (let* ((type (native-piece-type p))
                   (p-white (queen:is-white? p))
                   (own (eql p-white white))
                   (square (+ (* (if white rank (- 7 rank)) 8) file)))
              (push (+ (* (+ (if own 0 6) type) 64) square) features)
              (incf material (* (if p-white 1 -1) (aref #(1 3 3 5 9 0) type)))
              (case type
                ((0 3 4) (setf major-or-pawn t))
                (1 (incf knights))
                (2 (setf bishop-colors (logior bishop-colors (ash 1 (mod (+ rank file) 2)))))))))))
    (loop for mask in (if white '(1 2 4 8) '(4 8 1 2))
          for i from 768
          when (logtest mask (queen:game-state *game*)) do (push i features))
    (when ep (push (+ 772 (queen:index-col ep)) features))
    (let ((terminal
            (cond ((null moves) (if (queen:attacked? *game*) (- turn) 0))
                  ;; Both sides lack mating material exactly when only kings,
                  ;; one knight total, or bishops on a single square color exist.
                  ;; Multiple knights or mixed minor pieces are not auto-draws.
                  ((and (not major-or-pawn)
                        (or (and (zerop bishop-colors) (<= knights 1))
                            (and (zerop knights) (member bishop-colors '(1 2)))))
                   0)
                  ;; Claim current-position 50/threefold immediately. This also
                  ;; covers automatic 75/fivefold; checkmate takes precedence.
                  ((>= (queen:game-halfmove *game*) 100) 0)
                  ((>= (+ (if hypothetical 1 0) (gethash (position-key moves) *history* 0)) 3) 0)
                  (t nil))))
      (list turn terminal material (sort features #'<)))))

(defun native-snapshot ()
  (let ((moves (native-legal-moves)))
    (list (native-state moves)
          (loop for (uci . move) in
                (sort (mapcar (lambda (m) (cons (native-move-text m) m)) moves)
                      #'string< :key #'car)
                collect (list uci
                              (queen:with-move (*game* move)
                                (native-state (native-legal-moves) t)))))))

(defun native-perft (depth)
  (if (zerop depth) 1
      (loop for m in (native-legal-moves)
            sum (queen:with-move (*game* m t)
                  (native-perft (1- depth))))))
