(asdf:defsystem "scruffy-pawn"
  :description "Native Pawn transformer reference and batched policy-guided chess search"
  :depends-on ("scruffy-chess" "lisplighter/graph")
  :serial t
  :components ((:file "pawn/model") (:file "pawn/search")))

(asdf:defsystem "scruffy-pawn/qpu"
  :description "Optional Pi GPU-accelerated flattened linear batches"
  :depends-on ("scruffy-pawn" "lisplighter/graph-qpu")
  :components ((:file "pawn/qpu")))

(asdf:defsystem "scruffy-pawn/resident"
  :description "GPU-resident Pawn FP32 forward graph"
  :depends-on ("scruffy-pawn" "lisplighter/resident-vulkan")
  :components ((:file "pawn/resident")))

(asdf:defsystem "scruffy-pawn/chessformer"
  :description "Native 9.24M ChessTransformer policy/value model"
  :depends-on ("scruffy-pawn")
  :components ((:file "pawn/chessformer")))

(asdf:defsystem "scruffy-pawn/chessformer-resident"
  :description "Fully device-resident 9.24M ChessTransformer inference"
  :depends-on ("scruffy-pawn/chessformer" "scruffy-pawn/resident")
  :components ((:file "pawn/chessformer-resident")))
