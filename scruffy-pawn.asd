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
